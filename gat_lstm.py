"""
GAT + LSTM model for lane-change intention and trajectory prediction.

Reads the same windowed datasets as lstm_baseline.py. A per-frame graph
attention layer lets the MV node attend over the four surrounding vehicle
slots (HV, TVM, PVM, PVH); the resulting context sequence is fed into a
bidirectional LSTM encoder, and a non-autoregressive LSTM decoder with a
learned step embedding emits the future velocity in a single forward pass.
Multi-task loss = cross-entropy + Huber.

Optionally logs to Weights & Biases. Set USE_WANDB=False below to disable.
"""

import json
import math
import os
import pickle
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score,
                              precision_recall_fscore_support, roc_auc_score)
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

import wandb

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)


# Pick which preprocessed split to train on.
# DATA_MODEL_ID names the folder under ./processed/. MODEL_ID is the GAT
# variant identifier used for hyperparameter lookup and naming.
DATA_MODEL_ID = 'm2'
MODEL_ID      = 'gat_m2'

# Cross-dataset ablation. None means train on the pooled set; 'highD' or
# 'exiD' restricts the training and validation splits to one source.
TRAIN_DATASET_FILTER = None
assert TRAIN_DATASET_FILTER in (None, 'highD', 'exiD')

RUN_ID = MODEL_ID if TRAIN_DATASET_FILTER is None else f"{MODEL_ID}_{TRAIN_DATASET_FILTER}only"

_VALID_DATA_IDS  = ('m1', 'm2', 'm3', 'm_sliding',
                    'm1_p2', 'm2_p2', 'm3_p2', 'm_sliding_p2')
_VALID_MODEL_IDS = tuple(f'gat_{m}' for m in _VALID_DATA_IDS)
assert DATA_MODEL_ID in _VALID_DATA_IDS, f"DATA_MODEL_ID must be one of {_VALID_DATA_IDS} (got {DATA_MODEL_ID})"
assert MODEL_ID      in _VALID_MODEL_IDS, f"MODEL_ID must be one of {_VALID_MODEL_IDS} (got {MODEL_ID})"


# Path resolution. On Colab, mount Drive.
try:
    import google.colab  # type: ignore
    ON_COLAB = True
except ImportError:
    ON_COLAB = False

if ON_COLAB:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    BASE_DIR = Path('/content/drive/MyDrive/GNNLstm')
else:
    BASE_DIR = Path('.')

PROCESSED_DIR = BASE_DIR / 'processed' / DATA_MODEL_ID
MODELS_DIR    = BASE_DIR / 'models'    / RUN_ID
RESULTS_DIR   = BASE_DIR / 'results'   / RUN_ID
for d in [MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


with open(PROCESSED_DIR / 'model_config.json') as f:
    _cfg = json.load(f)

OBS_FRAMES  = _cfg['OBS_FRAMES']
PRED_FRAMES = _cfg['PRED_FRAMES']
N_FEATURES  = _cfg['n_features']
N_STATIC    = _cfg['n_static']
N_CLASSES   = 2
N_OUT_DIMS  = 2
FRAME_RATE  = 25

H_1s   = min(  FRAME_RATE, PRED_FRAMES)
H_2s   = min(2*FRAME_RATE, PRED_FRAMES)
H_3s   = min(3*FRAME_RATE, PRED_FRAMES)
H_5s   = min(5*FRAME_RATE, PRED_FRAMES)
H_FULL = PRED_FRAMES


# Graph layout. These must match what preprocessing produced:
#   MV ego columns: 6  (mv_lonVel, mv_latVel, mv_lonAcc, mv_latAcc, mv_latPos, mv_laneWidth)
#   SV roles:       4  (hv, tvm, pvm, pvh)
#   Cols per SV:    6  (d_lon, d_lat, dv_lon, dv_lat, da_lon, da_lat)
N_MV_EGO  = 6
N_SV      = 4
N_SV_FEAT = (N_FEATURES - N_MV_EGO) // N_SV


# Per-model hyperparameters.
hp = {
    'gat_m1': dict(GAT_DIM=64, GAT_HEADS=4,
                   HIDDEN_SIZE=128, NUM_LAYERS=2, DEC_NUM_LAYERS=2,
                   DROPOUT=0.2, STATIC_EMBED_DIM=32,
                   BATCH_SIZE=64,  LEARNING_RATE=1e-3, WEIGHT_DECAY=1e-4,
                   NUM_EPOCHS=100, PATIENCE=15, ALPHA=0.1, GRAD_CLIP=1.0),
    'gat_m2': dict(GAT_DIM=64, GAT_HEADS=4,
                   HIDDEN_SIZE=128, NUM_LAYERS=2, DEC_NUM_LAYERS=1,
                   DROPOUT=0.2, STATIC_EMBED_DIM=32,
                   BATCH_SIZE=512, LEARNING_RATE=1e-3, WEIGHT_DECAY=1e-4,
                   NUM_EPOCHS=100, PATIENCE=15, ALPHA=0.1, GRAD_CLIP=1.0),
    'gat_m3': dict(GAT_DIM=64, GAT_HEADS=4,
                   HIDDEN_SIZE=128, NUM_LAYERS=2, DEC_NUM_LAYERS=2,
                   DROPOUT=0.2, STATIC_EMBED_DIM=32,
                   BATCH_SIZE=64,  LEARNING_RATE=1e-3, WEIGHT_DECAY=1e-4,
                   NUM_EPOCHS=100, PATIENCE=15, ALPHA=0.05, GRAD_CLIP=1.0),
}
hp.setdefault('gat_m_sliding',    hp['gat_m2'])
hp.setdefault('gat_m1_p2',        hp['gat_m1'])
hp.setdefault('gat_m2_p2',        hp['gat_m2'])
hp.setdefault('gat_m3_p2',        hp['gat_m3'])
hp.setdefault('gat_m_sliding_p2', hp['gat_m2'])
hp = hp[MODEL_ID]


NUM_WORKERS = 0
PERSISTENT  = NUM_WORKERS > 0

GAT_DIM          = hp['GAT_DIM']
GAT_HEADS        = hp['GAT_HEADS']
HIDDEN_SIZE      = hp['HIDDEN_SIZE']
NUM_LAYERS       = hp['NUM_LAYERS']
DEC_NUM_LAYERS   = hp['DEC_NUM_LAYERS']
DROPOUT          = hp['DROPOUT']
STATIC_EMBED_DIM = hp['STATIC_EMBED_DIM']
BATCH_SIZE       = hp['BATCH_SIZE']
LEARNING_RATE    = hp['LEARNING_RATE']
WEIGHT_DECAY     = hp['WEIGHT_DECAY']
NUM_EPOCHS       = hp['NUM_EPOCHS']
PATIENCE         = hp['PATIENCE']
ALPHA            = hp['ALPHA']
GRAD_CLIP        = hp['GRAD_CLIP']

if torch.cuda.is_available():
    BATCH_SIZE = 512


if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


print(f"Model       : {MODEL_ID.upper()}  (data={DATA_MODEL_ID}, cutoff={_cfg.get('cutoff_mode','?')})")
print(f"Run ID      : {RUN_ID}   (TRAIN_DATASET_FILTER={TRAIN_DATASET_FILTER!r})")
print(f"Environment : {'Colab' if ON_COLAB else 'local'}   BASE_DIR={BASE_DIR}")
print(f"Device      : {DEVICE}")
print(f"Obs={OBS_FRAMES}f  Pred={PRED_FRAMES}f  Features={N_FEATURES}  "
      f"Static={N_STATIC}  N_SV={N_SV}  N_SV_FEAT={N_SV_FEAT}")
print(f"Target dims : {N_OUT_DIMS}  (col0=x_disp, col1=y_disp)")
print(f"Hidden={HIDDEN_SIZE}  Layers={NUM_LAYERS}  LR={LEARNING_RATE}  "
      f"BS={BATCH_SIZE}  Alpha={ALPHA}")
print(f"Horizons    : 1s={H_1s}f  2s={H_2s}f  3s={H_3s}f  5s={H_5s}f  full={H_FULL}f")


# Weights & Biases. Run `wandb login` in your shell once before the first
# online run, or set USE_WANDB=False to disable network logging.
USE_WANDB     = True
WANDB_PROJECT = 'thesis-gat-lstm'
WANDB_ENTITY  = None

wandb.init(
    project = WANDB_PROJECT,
    entity  = WANDB_ENTITY,
    name    = RUN_ID,
    group   = MODEL_ID,
    mode    = 'online' if USE_WANDB else 'disabled',
    tags    = [
        DATA_MODEL_ID,
        f"cutoff={_cfg.get('cutoff_mode','?')}",
        f"pred_end={_cfg.get('pred_end_mode','?')}",
        f"dataset_filter={TRAIN_DATASET_FILTER or 'pooled'}",
    ],
    config  = {
        **hp,
        'DATA_MODEL_ID':        DATA_MODEL_ID,
        'MODEL_ID':             MODEL_ID,
        'RUN_ID':               RUN_ID,
        'OBS_FRAMES':           OBS_FRAMES,
        'PRED_FRAMES':          PRED_FRAMES,
        'N_FEATURES':           N_FEATURES,
        'N_STATIC':             N_STATIC,
        'N_SV':                 N_SV,
        'N_SV_FEAT':            N_SV_FEAT,
        'FRAME_RATE':           FRAME_RATE,
        'TRAIN_DATASET_FILTER': TRAIN_DATASET_FILTER,
        'cutoff_mode':          _cfg.get('cutoff_mode'),
        'pred_end_mode':        _cfg.get('pred_end_mode'),
        'device':               str(DEVICE),
    },
    reinit = True,
)
if USE_WANDB and wandb.run is not None:
    print(f"wandb run -> {wandb.run.name}   {wandb.run.url}")
else:
    print("wandb: disabled (USE_WANDB=False)")


# Dataset wrapper. Pre-tensorises numeric fields once so __getitem__ becomes
# a dict lookup. String metadata (dataset/track/scenario) stays on
# self.samples for eval code that iterates the list directly but is not
# returned from __getitem__ (default_collate would otherwise turn strings
# into lists of strings).

class LaneChangeDataset(Dataset):
    _TENSOR_KEYS = ('x_obs', 'x_static', 'temporal_mask', 'sv_mask', 'y_target',
                    'label', 'sample_id', 't_to_cutoff_frames')

    def __init__(self, samples):
        raw = samples.samples if hasattr(samples, 'samples') else list(samples)
        self.samples = []
        for s in raw:
            entry = {
                'x_obs':         torch.as_tensor(np.asarray(s['x_obs'],         dtype=np.float32)),
                'x_static':      torch.as_tensor(np.asarray(s['x_static'],      dtype=np.float32)),
                'y_target':      torch.as_tensor(np.asarray(s['y_target'],      dtype=np.float32)),
                'temporal_mask': torch.as_tensor(np.asarray(s['temporal_mask'], dtype=np.float32)),
                'sv_mask':       torch.as_tensor(np.asarray(s['sv_mask'],       dtype=np.float32)),
                'label':         torch.tensor(int(s['label']),     dtype=torch.long),
                'sample_id':     torch.tensor(int(s['sample_id']), dtype=torch.long),
            }
            if 't_to_cutoff_frames' in s:
                entry['t_to_cutoff_frames'] = torch.tensor(int(s['t_to_cutoff_frames']),
                                                            dtype=torch.long)
            for meta in ('dataset', 'track', 'scenario'):
                if meta in s:
                    entry[meta] = s[meta]
            self.samples.append(entry)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {k: s[k] for k in self._TENSOR_KEYS if k in s}


def load_split(path):
    """Load a split. Prefers chunked files; falls back to the single
    `<split>_dataset.pt` if no chunks exist."""
    path   = Path(path)
    chunks = sorted(path.parent.glob(f'{path.stem}_chunk*.pt'))
    if chunks:
        merged = []
        for c in chunks:
            raw = torch.load(c, weights_only=False)
            merged.extend(raw.samples if hasattr(raw, 'samples') else list(raw))
        print(f'  Loaded {len(chunks)} chunks -> {len(merged)} samples from {path.stem}')
        return LaneChangeDataset(merged)
    if path.exists():
        raw = torch.load(path, weights_only=False)
        return LaneChangeDataset(raw.samples if hasattr(raw, 'samples') else raw)
    raise FileNotFoundError(f'No dataset at {path} (and no chunks alongside it)')


def filter_by_dataset(ds, dataset_tag):
    if dataset_tag is None:
        return ds
    filtered = [s for s in ds.samples if s['dataset'] == dataset_tag]
    print(f"  Filtered to '{dataset_tag}': {len(ds.samples)} -> {len(filtered)} samples")
    return LaneChangeDataset(filtered)


print(f"Loading datasets from {PROCESSED_DIR} ...")
print(f"TRAIN_DATASET_FILTER = {TRAIN_DATASET_FILTER!r}")

train_ds = filter_by_dataset(load_split(PROCESSED_DIR / 'train_dataset.pt'), TRAIN_DATASET_FILTER)
val_ds   = filter_by_dataset(load_split(PROCESSED_DIR / 'val_dataset.pt'),   TRAIN_DATASET_FILTER)
test_ds  = load_split(PROCESSED_DIR / 'test_dataset.pt')

test_ds_highD = load_split(PROCESSED_DIR / 'test_dataset_highD.pt')
test_ds_exiD  = load_split(PROCESSED_DIR / 'test_dataset_exiD.pt')


pin = (DEVICE.type == 'cuda')
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                          num_workers=NUM_WORKERS, pin_memory=pin,
                          persistent_workers=PERSISTENT,
                          prefetch_factor=2 if PERSISTENT else None)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=pin,
                          persistent_workers=PERSISTENT,
                          prefetch_factor=2 if PERSISTENT else None)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS,
                          persistent_workers=PERSISTENT,
                          prefetch_factor=2 if PERSISTENT else None)


print(f"\nSplit composition (RUN_ID={RUN_ID}):")
for name, ds in [('train',          train_ds),
                  ('val',            val_ds),
                  ('test (pooled)',  test_ds),
                  ('test highD',     test_ds_highD),
                  ('test exiD',      test_ds_exiD)]:
    labels   = [int(s['label']) for s in ds.samples]
    datasets = [s['dataset']    for s in ds.samples]
    scn = dict(Counter('RLC' if l == 0 else 'LK' for l in labels))
    dsn = dict(Counter(datasets))
    print(f"  {name:16s}: {len(ds):5d}  scenarios={scn}  datasets={dsn}")


# Verify the target's last dim matches what the model expects.
b0 = next(iter(train_loader))
for k, v in b0.items():
    print(f"  {k:20s}: {tuple(v.shape)}")
assert b0['y_target'].shape[-1] == N_OUT_DIMS, (
    f"Expected last dim of y_target == {N_OUT_DIMS}, got {b0['y_target'].shape}. "
    "Re-run preprocessing_pipeline.py to regenerate 2D targets."
)


# Per-axis target stats (fit on TRAIN only, valid frames only). Used for
# diagnostics; the loss uses the preprocessor's StandardScaler so per-axis
# magnitudes are already balanced.
_ys = []
for _s in train_ds.samples:
    _y  = np.asarray(_s['y_target'],      dtype=np.float32)
    _tm = np.asarray(_s['temporal_mask'], dtype=np.float32)[OBS_FRAMES:]
    _ys.append(_y[(_tm > 0.5)])
_ys = np.concatenate(_ys, axis=0)
Y_MEAN = np.nanmean(_ys, axis=0)
Y_STD  = np.nanstd (_ys, axis=0).clip(min=1e-3)
Y_STD_T = torch.tensor(Y_STD, dtype=torch.float32, device=DEVICE)
print(f"\ny_target stats (train, valid frames):  "
      f"mean={Y_MEAN.round(3).tolist()}  std={Y_STD.round(3).tolist()}")

# Per-step delta stats. Under teacher forcing the effective per-step error
# is the delta error, hence delta-std is the right reference scale.
_deltas = []
for _s in train_ds.samples:
    _y      = np.nan_to_num(np.asarray(_s['y_target'], dtype=np.float32), nan=0.0)
    _tm     = np.asarray(_s['temporal_mask'], dtype=np.float32)[OBS_FRAMES:]
    _y_prev = np.concatenate([np.zeros((1, 2), dtype=np.float32), _y[:-1]], axis=0)
    _delta  = _y - _y_prev
    _deltas.append(_delta[(_tm > 0.5)])
_deltas = np.concatenate(_deltas, axis=0)
Y_DELTA_MEAN = np.nanmean(_deltas, axis=0)
Y_DELTA_STD  = np.nanstd (_deltas, axis=0).clip(min=1e-3)
Y_DELTA_STD_T = torch.tensor(Y_DELTA_STD, dtype=torch.float32, device=DEVICE)
print(f"delta stats (train, valid frames):     "
      f"mean={Y_DELTA_MEAN.round(3).tolist()}  std={Y_DELTA_STD.round(3).tolist()}")

with open(MODELS_DIR / 'y_target_stats.pkl', 'wb') as _f:
    pickle.dump({'mean': Y_MEAN, 'std': Y_STD,
                 'delta_mean': Y_DELTA_MEAN, 'delta_std': Y_DELTA_STD}, _f)
print(f"Saved {MODELS_DIR / 'y_target_stats.pkl'}")


# Graph attention over surrounding vehicles. MV is the query node; the
# four SV slots provide keys and values. Per-head attention; absent SVs
# are zeroed before projection so the sentinel fill values cannot leak
# into the aggregate.

class SVGraphAttention(nn.Module):
    def __init__(self, mv_dim, sv_dim, n_sv, n_heads, head_dim, dropout=0.1):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = head_dim
        self.scale    = math.sqrt(head_dim)
        self.n_sv     = n_sv

        attn_dim = n_heads * head_dim

        self.W_q  = nn.Linear(mv_dim,   attn_dim, bias=False)
        self.W_k  = nn.Linear(sv_dim,   attn_dim, bias=False)
        self.W_v  = nn.Linear(sv_dim,   attn_dim, bias=False)
        self.W_o  = nn.Linear(attn_dim, attn_dim)
        self.W_mv = nn.Linear(mv_dim,   attn_dim)

        self.norm_mv  = nn.LayerNorm(attn_dim)
        self.norm_agg = nn.LayerNorm(attn_dim)
        self.norm_out = nn.LayerNorm(attn_dim * 2)
        self.drop     = nn.Dropout(dropout)

        self.out_dim = attn_dim * 2

        for w in [self.W_q, self.W_k, self.W_v, self.W_o, self.W_mv]:
            nn.init.xavier_uniform_(w.weight)
            if w.bias is not None:
                nn.init.zeros_(w.bias)

    def forward(self, mv_feat, sv_feat, pres):
        B = mv_feat.shape[0]
        H, D = self.n_heads, self.head_dim

        sv_clean = sv_feat * pres.unsqueeze(-1)

        q = self.W_q(mv_feat).view(B, H, D)
        k = self.W_k(sv_clean).view(B, self.n_sv, H, D).permute(0, 2, 1, 3)
        v = self.W_v(sv_clean).view(B, self.n_sv, H, D).permute(0, 2, 1, 3)

        scores = torch.einsum('bhd,bhnd->bhn', q, k) / self.scale

        attn_mask = (pres < 0.5).unsqueeze(1)
        scores = scores.masked_fill(attn_mask, float('-inf'))
        all_absent = attn_mask.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(all_absent.expand_as(scores), 0.0)

        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)

        agg = torch.einsum('bhn,bhnd->bhd', attn, v).reshape(B, H * D)
        agg = self.W_o(agg)

        mv_proj = self.W_mv(mv_feat)
        out = torch.cat([self.norm_mv(mv_proj), self.norm_agg(agg)], dim=-1)
        out = self.norm_out(out)
        return out


class GATLSTMEncoder(nn.Module):
    def __init__(self, n_mv_ego, n_sv, n_sv_feat, gat_dim, gat_heads,
                 hidden_size, num_layers, dropout):
        super().__init__()
        self.n_mv_ego  = n_mv_ego
        self.n_sv      = n_sv
        self.n_sv_feat = n_sv_feat

        self.gat = SVGraphAttention(
            mv_dim   = n_mv_ego,
            sv_dim   = n_sv_feat,
            n_sv     = n_sv,
            n_heads  = gat_heads,
            head_dim = gat_dim // gat_heads,
            dropout  = dropout,
        )
        gat_out = self.gat.out_dim

        self.lstm = nn.LSTM(
            input_size    = gat_out,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = dropout if num_layers > 1 else 0.0,
        )
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)

    def forward(self, x_obs, sv_pres, lengths):
        B, T, _ = x_obs.shape

        mv_seq = x_obs[:, :, :self.n_mv_ego]
        sv_seq = x_obs[:, :, self.n_mv_ego:].reshape(B, T, self.n_sv, self.n_sv_feat)

        mv_flat = mv_seq.reshape(B * T, self.n_mv_ego)
        sv_flat = sv_seq.reshape(B * T, self.n_sv, self.n_sv_feat)
        pr_flat = sv_pres.reshape(B * T, self.n_sv)

        gat_flat = self.gat(mv_flat, sv_flat, pr_flat)
        gat_seq  = gat_flat.reshape(B, T, -1)

        packed = nn.utils.rnn.pack_padded_sequence(
            gat_seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        fwd = h[-2]
        bwd = h[-1]
        return torch.cat([fwd, bwd], dim=-1)


class StaticMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim,  out_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class IntentionHead(nn.Module):
    def __init__(self, context_size, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_size, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),           nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class TrajectoryDecoder(nn.Module):
    """Non-autoregressive LSTM decoder with a learned step embedding.

    Per-step LSTM input is [context | class_probs | step_emb[t]]. The decoder
    emits all pred_frames in a single LSTM pass; there is no feedback from
    previous predictions. Output is per-step scaled velocity, matching the
    y_target format produced by preprocessing.
    """
    STEP_EMB_DIM = 16

    def __init__(self, context_size, hidden_size, num_layers, pred_frames, dropout):
        super().__init__()
        self.pred_frames = pred_frames
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        dec_input_size = context_size + N_CLASSES + self.STEP_EMB_DIM

        self.step_emb = nn.Embedding(pred_frames, self.STEP_EMB_DIM)
        self.ctx_norm = nn.LayerNorm(context_size)
        self.init_h   = nn.Linear(context_size, hidden_size * num_layers)
        self.init_c   = nn.Linear(context_size, hidden_size * num_layers)
        self.lstm     = nn.LSTM(dec_input_size, hidden_size, num_layers,
                                batch_first=True,
                                dropout=dropout if num_layers > 1 else 0.0)
        self.drop     = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, 2)

    def forward(self, context, class_probs):
        B = context.size(0)
        T = self.pred_frames
        device = context.device

        ctx = self.ctx_norm(context)
        h0  = self.init_h(ctx).view(B, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()
        c0  = self.init_c(ctx).view(B, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()

        ctx_cls = torch.cat([context, class_probs], dim=-1).unsqueeze(1).expand(-1, T, -1)
        steps   = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        step_e  = self.step_emb(steps)
        step_in = torch.cat([ctx_cls, step_e], dim=-1).contiguous()

        out, _ = self.lstm(step_in, (h0, c0))
        return self.out_proj(self.drop(out))


class MultiTaskGATLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_frames = OBS_FRAMES

        self.encoder = GATLSTMEncoder(
            n_mv_ego    = N_MV_EGO,
            n_sv        = N_SV,
            n_sv_feat   = N_SV_FEAT,
            gat_dim     = GAT_DIM,
            gat_heads   = GAT_HEADS,
            hidden_size = HIDDEN_SIZE,
            num_layers  = NUM_LAYERS,
            dropout     = DROPOUT,
        )
        enc_out = HIDDEN_SIZE * 2
        fused   = enc_out + STATIC_EMBED_DIM

        self.static_mlp  = StaticMLP(N_STATIC, STATIC_EMBED_DIM)
        self.intent_head = IntentionHead(fused, N_CLASSES, dropout=0.3)
        self.traj_dec    = TrajectoryDecoder(fused, HIDDEN_SIZE, DEC_NUM_LAYERS,
                                              PRED_FRAMES, DROPOUT)

    def forward(self, x_obs, x_static, temporal_mask, sv_mask):
        sv_pres = sv_mask[:, :self.obs_frames, :]
        lengths = temporal_mask[:, :self.obs_frames].sum(dim=1).long().clamp(min=1)
        ctx_enc = self.encoder(x_obs, sv_pres, lengths)
        ctx_st  = self.static_mlp(x_static)
        ctx     = torch.cat([ctx_enc, ctx_st], dim=-1)

        logits      = self.intent_head(ctx)
        class_probs = torch.softmax(logits, dim=-1).detach()
        traj        = self.traj_dec(ctx, class_probs)
        return logits, traj


model = MultiTaskGATLSTM().to(DEVICE)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters  : {total_params:,}")

# Quick forward smoke test.
with torch.no_grad():
    _lo, _tr = model(
        torch.randn(4, OBS_FRAMES, N_FEATURES).to(DEVICE),
        torch.randn(4, N_STATIC).to(DEVICE),
        torch.ones(4, OBS_FRAMES + PRED_FRAMES).to(DEVICE),
        torch.ones(4, OBS_FRAMES + PRED_FRAMES, N_SV).to(DEVICE),
    )
print(f"logits shape: {tuple(_lo.shape)}  traj shape: {tuple(_tr.shape)}")


# Training utilities.

criterion_cls = nn.CrossEntropyLoss()
optimizer     = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler     = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                            factor=0.5, patience=5)

BEST_MODEL_PATH = MODELS_DIR / f'best_model_{RUN_ID}.pt'

# Mixed precision on CUDA. BF16 has the same dynamic range as FP32 so we
# do not need GradScaler in practice; the scaler is left in for the (rare)
# case where someone switches AMP_DTYPE to float16.
USE_AMP    = (DEVICE.type == 'cuda')
AMP_DTYPE  = torch.bfloat16
amp_scaler = GradScaler('cuda', enabled=USE_AMP and AMP_DTYPE == torch.float16)


def traj_loss_2d(pred, target, pred_mask):
    """SmoothL1 (Huber) loss on scaled-velocity predictions."""
    target   = target.nan_to_num(0.0)
    per_elem = F.smooth_l1_loss(pred, target, reduction='none', beta=1.0)
    per_step = per_elem.sum(dim=-1)
    return (per_step * pred_mask).sum() / pred_mask.sum().clamp(min=1.0)


def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    tot_loss = tot_cls = tot_traj = tot_ade = 0.0
    n = 0
    correct = total = 0

    ctx_mgr = torch.enable_grad() if train else torch.no_grad()
    with ctx_mgr:
        for b in loader:
            xo  = b['x_obs'].to(DEVICE).nan_to_num(0.0)
            xs  = b['x_static'].to(DEVICE)
            tm  = b['temporal_mask'].to(DEVICE)
            yt  = b['y_target'].nan_to_num(0.0).to(DEVICE)
            lb  = b['label'].to(DEVICE)
            svm = b['sv_mask'].nan_to_num(0.0).to(DEVICE)

            with autocast('cuda', dtype=AMP_DTYPE, enabled=USE_AMP):
                logits, traj_pred = model(xo, xs, tm, svm)
                pred_mask = tm[:, OBS_FRAMES:]
                l_cls  = criterion_cls(logits, lb)
                l_traj = traj_loss_2d(traj_pred, yt, pred_mask)
                loss   = ALPHA * l_cls + (1 - ALPHA) * l_traj

            if train:
                optimizer.zero_grad()
                if amp_scaler.is_enabled():
                    amp_scaler.scale(loss).backward()
                    amp_scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    optimizer.step()

            bs        = xo.size(0)
            tot_loss += loss.item()  * bs
            tot_cls  += l_cls.item() * bs
            tot_traj += l_traj.item() * bs
            n        += bs
            correct  += (logits.argmax(1) == lb).sum().item()
            total    += lb.size(0)

            with torch.no_grad():
                err = torch.sqrt(((traj_pred.float() - yt) ** 2).sum(dim=-1).clamp(min=0.0))
                ade_b = (err * pred_mask).sum(dim=1) / pred_mask.sum(dim=1).clamp(min=1)
                tot_ade += ade_b.sum().item()

    return dict(
        loss = tot_loss / n,
        cls  = tot_cls  / n,
        traj = tot_traj / n,
        acc  = correct  / total,
        ade  = tot_ade  / n,
    )


# Class distribution summary.
LABEL_NAMES = {0: 'RLC', 1: 'LK'}


def class_dist(ds, name):
    c = Counter(int(s['label']) for s in ds.samples)
    total = sum(c.values())
    print(f"  {name:12s} n={total:6d}  " +
          "  ".join(f"{LABEL_NAMES[k]}={v} ({100*v/total:5.1f}%)" for k, v in sorted(c.items())))
    return c


print("Class distribution:")
class_dist(train_ds,       'train')
class_dist(val_ds,         'val')
class_dist(test_ds,        'test (pool)')
class_dist(test_ds_highD,  'test_highD')
class_dist(test_ds_exiD,   'test_exiD')


# Training loop.
# Best model is selected on validation trajectory loss (cls plateaus
# quickly while traj keeps improving). The LR scheduler tracks the
# same metric.

history       = []
best_val_traj = float('inf')
patience_cnt  = 0
best_epoch    = 0

if USE_WANDB and wandb.run is not None:
    wandb.watch(model, log='gradients', log_freq=200)


for epoch in range(1, NUM_EPOCHS + 1):
    tr = run_epoch(train_loader, train=True)
    va = run_epoch(val_loader,   train=False)
    scheduler.step(va['traj'])

    history.append({'epoch': epoch, 'train': tr, 'val': va})

    wandb.log({
        'epoch':         epoch,
        'lr':            optimizer.param_groups[0]['lr'],
        **{f'train/{k}': v for k, v in tr.items()},
        **{f'val/{k}':   v for k, v in va.items()},
        'best_val_traj': best_val_traj,
        'best_epoch':    best_epoch,
    }, step=epoch)

    improved = va['traj'] < best_val_traj
    if improved:
        best_val_traj = va['traj']
        best_epoch    = epoch
        torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                    'val_loss': va['loss'], 'val_traj': best_val_traj}, BEST_MODEL_PATH)
        patience_cnt = 0
        tag = '*'
    else:
        patience_cnt += 1
        tag = ''

    if epoch % 5 == 0 or improved:
        print(f"Ep {epoch:3d} | "
              f"tr loss={tr['loss']:.4f} cls={tr['cls']:.4f} traj={tr['traj']:.4f} acc={tr['acc']:.3f} ade_z={tr['ade']:.3f} | "
              f"va loss={va['loss']:.4f} cls={va['cls']:.4f} traj={va['traj']:.4f} acc={va['acc']:.3f} ade_z={va['ade']:.3f} {tag}")

    if patience_cnt >= PATIENCE:
        print(f"Early stopping at epoch {epoch}")
        break


with open(RESULTS_DIR / f'training_history_{RUN_ID}.json', 'w') as f:
    json.dump(history, f, indent=2)

print(f"Best val traj loss: {best_val_traj:.4f}  (epoch {best_epoch})  ->  {BEST_MODEL_PATH}")

if wandb.run is not None:
    wandb.run.summary['best_epoch']        = best_epoch
    wandb.run.summary['best_val_traj']     = best_val_traj
    if best_epoch:
        va_best = history[best_epoch - 1]['val']
        for k, v in va_best.items():
            wandb.run.summary[f'best_val/{k}'] = v
    if USE_WANDB and BEST_MODEL_PATH.exists():
        art = wandb.Artifact(f'best_model_{RUN_ID}', type='model',
                             metadata={'best_epoch': best_epoch,
                                       'val_traj':   float(best_val_traj)})
        art.add_file(str(BEST_MODEL_PATH))
        wandb.log_artifact(art)


# Training curves.
epochs = [h['epoch'] for h in history]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, key, title in zip(axes,
                          ['loss', 'cls',  'traj'],
                          ['Total loss', 'Cls loss', 'Traj MSE']):
    ax.plot(epochs, [h['train'][key] for h in history], label='train')
    ax.plot(epochs, [h['val'][key]   for h in history], label='val')
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / f'training_curves_{RUN_ID}.png', dpi=120)
plt.show()


# Evaluation.
# Load the best checkpoint. Model outputs are per-step scaled velocity;
# we unscale and integrate to position (metres) for the trajectory metrics.
with open(PROCESSED_DIR / 'scaler_target.pkl', 'rb') as _f:
    _st_dict = pickle.load(_f)
TARGET_SCALER = _st_dict['scaler']
TGT_MEAN_T  = torch.tensor(TARGET_SCALER.mean_,  dtype=torch.float32)
TGT_SCALE_T = torch.tensor(TARGET_SCALER.scale_, dtype=torch.float32)


def velocity_to_position(vel_scaled, mean_t=TGT_MEAN_T, scale_t=TGT_SCALE_T,
                         frame_rate=FRAME_RATE):
    """Z-scored velocity (B, T, 2) -> cumulative displacement (B, T, 2) in metres."""
    mean_t  = mean_t.to(vel_scaled.device)
    scale_t = scale_t.to(vel_scaled.device)
    vel_ms  = vel_scaled * scale_t + mean_t
    return torch.cumsum(vel_ms, dim=1) / frame_rate


_ckpt = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
if isinstance(_ckpt, dict) and 'model_state' in _ckpt:
    model.load_state_dict(_ckpt['model_state'])
    print(f"Loaded best model from epoch {_ckpt['epoch']}  (val_loss={_ckpt['val_loss']:.4f})")
else:
    model.load_state_dict(_ckpt)
    print("Loaded best model (raw state dict)")
model.eval()


@torch.no_grad()
def collect_predictions(loader):
    all_logits, all_labels = [], []
    all_traj_pred, all_traj_tgt = [], []
    all_tmask, all_sids = [], []
    for b in loader:
        xo  = b['x_obs'].to(DEVICE).nan_to_num(0.0)
        xs  = b['x_static'].to(DEVICE)
        tm  = b['temporal_mask'].to(DEVICE)
        yt  = b['y_target'].to(DEVICE).nan_to_num(0.0)
        lb  = b['label'].to(DEVICE)
        svm = b['sv_mask'].nan_to_num(0.0).to(DEVICE)

        lo, tp = model(xo, xs, tm, svm)

        all_logits.append(lo.cpu())
        all_labels.append(lb.cpu())
        all_traj_pred.append(tp.cpu())
        all_traj_tgt.append(yt.cpu())
        all_tmask.append(tm.cpu())
        all_sids.append(b['sample_id'].cpu())

    return (torch.cat(all_logits), torch.cat(all_labels),
            torch.cat(all_traj_pred), torch.cat(all_traj_tgt),
            torch.cat(all_tmask), torch.cat(all_sids))


collected = {}
for tag, tds in [('pooled', test_ds), ('highD', test_ds_highD), ('exiD', test_ds_exiD)]:
    loader = DataLoader(tds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    collected[tag] = collect_predictions(loader)
    print(f"Collected [{tag}]: {len(tds)} samples")

lo, lb, _, _, _, _ = collected['pooled']
AL_pool = lb.numpy()
AP_pool = lo.argmax(1).numpy()
print("\n=== Classification (pooled test) ===")
print(classification_report(AL_pool, AP_pool, target_names=['RLC', 'LK'], digits=3))
print("Confusion matrix (pooled):")
print(confusion_matrix(AL_pool, AP_pool))


# Per-sample and aggregated trajectory metrics.

def per_sample_traj_errors(y_pred, y_target, pred_mask):
    y_target = y_target.nan_to_num(0.0)
    diff     = y_pred - y_target
    sq_step  = (diff ** 2).sum(dim=-1)
    err      = torch.sqrt(sq_step.clamp(min=0.0))

    err_lon = diff[..., 0].abs()
    err_lat = diff[..., 1].abs()
    sq_lon  = diff[..., 0] ** 2
    sq_lat  = diff[..., 1] ** 2

    m_err = err     * pred_mask
    m_sq  = sq_step * pred_mask
    valid = pred_mask.sum(dim=1).clamp(min=1)

    ade  = m_err.sum(dim=1) / valid
    rmse = torch.sqrt(m_sq.sum(dim=1) / valid)

    cumsum   = pred_mask.cumsum(dim=1)
    last_idx = (cumsum == pred_mask.sum(dim=1, keepdim=True)).float().argmax(dim=1).clamp(max=err.shape[1] - 1)
    arange   = torch.arange(len(err))
    fde      = err    [arange, last_idx]
    fde_lon  = err_lon[arange, last_idx]
    fde_lat  = err_lat[arange, last_idx]

    return {'ade': ade, 'rmse': rmse, 'fde': fde,
            'fde_lon': fde_lon, 'fde_lat': fde_lat,
            '_err': err, '_sq': sq_step, '_mask': pred_mask,
            '_err_lon': err_lon, '_err_lat': err_lat,
            '_sq_lon': sq_lon,   '_sq_lat': sq_lat}


def _horizon_mean(metric_masked, pred_mask, horizon):
    hm  = pred_mask[:, :horizon]
    hv  = metric_masked[:, :horizon]
    per = hv.sum(dim=1) / hm.sum(dim=1).clamp(min=1)
    return per.mean().item()


def _horizon_rmse(sq_masked, pred_mask, horizon):
    hm  = pred_mask[:, :horizon]
    hs  = sq_masked[:, :horizon]
    per = torch.sqrt(hs.sum(dim=1) / hm.sum(dim=1).clamp(min=1))
    return per.mean().item()


def traj_metrics_at_horizons(e, labels):
    pm = e['_mask']
    HORIZONS = [('1s', H_1s), ('2s', H_2s), ('3s', H_3s),
                ('5s', H_5s), ('full', H_FULL)]
    AXES = [('lon', e['_err_lon'], e['_sq_lon'], e['fde_lon']),
            ('lat', e['_err_lat'], e['_sq_lat'], e['fde_lat'])]

    out = {}

    m_err_2d = e['_err'] * pm
    m_sq_2d  = e['_sq']  * pm
    for name, H in HORIZONS:
        out[f'ADE_{name}']  = _horizon_mean(m_err_2d, pm, H)
        out[f'RMSE_{name}'] = _horizon_rmse(m_sq_2d,  pm, H)
    out['ADE_all']  = e['ade'].mean().item()
    out['RMSE_all'] = e['rmse'].mean().item()
    out['FDE_all']  = e['fde'].mean().item()

    for ax, err_ax, sq_ax, fde_ax in AXES:
        m_err = err_ax * pm
        m_sq  = sq_ax  * pm
        for name, H in HORIZONS:
            out[f'ADE_{ax}_{name}']  = _horizon_mean(m_err, pm, H)
            out[f'RMSE_{ax}_{name}'] = _horizon_rmse(m_sq,  pm, H)
        out[f'FDE_{ax}'] = fde_ax.mean().item()

    for tag, mask in [('RLC', labels == 0), ('LK', labels == 1)]:
        if mask.any():
            spm       = pm[mask]
            sm_err_2d = e['_err'][mask] * spm
            sm_sq_2d  = e['_sq'][mask]  * spm
            out[f'ADE_{tag}']  = e['ade'][mask].mean().item()
            out[f'RMSE_{tag}'] = e['rmse'][mask].mean().item()
            out[f'FDE_{tag}']  = e['fde'][mask].mean().item()
            for name, H in HORIZONS:
                out[f'ADE_{name}_{tag}']  = _horizon_mean(sm_err_2d, spm, H)
                out[f'RMSE_{name}_{tag}'] = _horizon_rmse(sm_sq_2d,  spm, H)
            for ax, err_ax, sq_ax, fde_ax in AXES:
                sm_err = err_ax[mask] * spm
                sm_sq  = sq_ax[mask]  * spm
                for name, H in HORIZONS:
                    out[f'ADE_{ax}_{name}_{tag}']  = _horizon_mean(sm_err, spm, H)
                    out[f'RMSE_{ax}_{name}_{tag}'] = _horizon_rmse(sm_sq,  spm, H)
                out[f'FDE_{ax}_{tag}'] = fde_ax[mask].mean().item()
        else:
            nan = float('nan')
            for k in ['ADE', 'RMSE', 'FDE']:
                out[f'{k}_{tag}'] = nan
            for name, _ in HORIZONS:
                out[f'ADE_{name}_{tag}']  = nan
                out[f'RMSE_{name}_{tag}'] = nan
            for ax, *_ in AXES:
                for name, _ in HORIZONS:
                    out[f'ADE_{ax}_{name}_{tag}']  = nan
                    out[f'RMSE_{ax}_{name}_{tag}'] = nan
                out[f'FDE_{ax}_{tag}'] = nan
    return out


def classification_metrics(labels_np, preds_np, probs_np):
    acc = accuracy_score(labels_np, preds_np)
    pr, rc, f1, _ = precision_recall_fscore_support(labels_np, preds_np,
                                                     labels=[0, 1], zero_division=0)
    f1_macro = f1_score(labels_np, preds_np, average='macro', zero_division=0)
    try:
        roc_auc = roc_auc_score(labels_np, probs_np[:, 1])
    except Exception:
        roc_auc = float('nan')
    return {'acc': float(acc),
            'P_RLC': float(pr[0]), 'R_RLC': float(rc[0]), 'F1_RLC': float(f1[0]),
            'P_LK':  float(pr[1]), 'R_LK':  float(rc[1]), 'F1_LK':  float(f1[1]),
            'F1_macro': float(f1_macro), 'ROC_AUC': float(roc_auc)}


test_results = {}
for tag in ['pooled', 'highD', 'exiD']:
    lo, lb, tp, yt, tm, sids = collected[tag]
    preds = lo.argmax(dim=1)
    probs = torch.softmax(lo, dim=1)
    pm    = tm[:, OBS_FRAMES:]

    tp_pos = velocity_to_position(tp)
    yt_pos = velocity_to_position(yt)

    cls_m  = classification_metrics(lb.numpy(), preds.numpy(), probs.numpy())
    errs   = per_sample_traj_errors(tp_pos, yt_pos, pm)
    traj_m = traj_metrics_at_horizons(errs, lb)

    test_results[tag] = {
        **cls_m, **traj_m,
        '_logits': lo, '_probs': probs, '_labels': lb, '_preds': preds,
        '_traj': tp_pos, '_target': yt_pos, '_tmask': pm, '_sids': sids,
        '_traj_vel_scaled': tp, '_target_vel_scaled': yt,
        '_ade': errs['ade'], '_fde': errs['fde'], '_rmse': errs['rmse'],
        '_err': errs['_err'], '_sq': errs['_sq'],
    }


res        = test_results['pooled']
labs       = res['_labels'].numpy()
preds_np   = res['_preds'].numpy()


# Per-dataset classification table.
print("\n" + "=" * 72)
print(" Classification per test dataset")
print("=" * 72)
print(f"{'':8s}  {'Acc':>6}  {'P_RLC':>7}  {'R_RLC':>7}  {'F1_RLC':>7}  "
      f"{'P_LK':>7}  {'R_LK':>7}  {'F1_LK':>7}  {'F1mac':>7}  {'AUC':>6}")
print("-" * 72)
for tag in ['pooled', 'highD', 'exiD']:
    r = test_results[tag]
    print(f"{tag:8s}  {r['acc']:6.3f}  {r['P_RLC']:7.3f}  {r['R_RLC']:7.3f}  {r['F1_RLC']:7.3f}  "
          f"{r['P_LK']:7.3f}  {r['R_LK']:7.3f}  {r['F1_LK']:7.3f}  "
          f"{r['F1_macro']:7.3f}  {r['ROC_AUC']:6.3f}")


# Trajectory metrics (2D Euclidean) per dataset and scenario.
print("\n" + "=" * 92)
print(" Trajectory metrics (2D Euclidean, metres). All / RLC / LK per test dataset.")
print("=" * 92)
print(f"{'dataset':8s} {'scen':4s} | {'RMSE@1s':>8} {'RMSE@2s':>8} {'RMSE@3s':>8} "
      f"{'RMSE@5s':>8} {'RMSE_full':>9} | {'ADE@1s':>7} {'ADE@2s':>7} {'ADE@3s':>7} {'FDE':>7}")
print("-" * 92)
for tag in ['pooled', 'highD', 'exiD']:
    r = test_results[tag]
    for scn in ['All', 'RLC', 'LK']:
        sfx = '' if scn == 'All' else f'_{scn}'
        pfx = '_all' if scn == 'All' else f'_{scn}'
        print(f"{tag:8s} {scn:4s} | "
              f"{r[f'RMSE_1s{sfx}']:8.3f} {r[f'RMSE_2s{sfx}']:8.3f} {r[f'RMSE_3s{sfx}']:8.3f} "
              f"{r[f'RMSE_5s{sfx}']:8.3f} {r[f'RMSE_full{sfx}']:9.3f} | "
              f"{r[f'ADE_1s{sfx}']:7.3f} {r[f'ADE_2s{sfx}']:7.3f} {r[f'ADE_3s{sfx}']:7.3f} "
              f"{r[f'FDE{pfx}']:7.3f}")
    print("-" * 92)


# Per-axis trajectory metrics.
_HORIZONS_PRINT = ['1s', '2s', '3s', '5s', 'full']
print("\n" + "=" * 100)
print(" Per-axis trajectory metrics (longitudinal lon / lateral lat, metres)")
print("=" * 100)
for tag in ['pooled', 'highD', 'exiD']:
    r = test_results[tag]
    for scn in ['All', 'RLC', 'LK']:
        sfx = '' if scn == 'All' else f'_{scn}'
        print(f"\n  [{tag}  {scn}]")
        print(f"  {'horizon':>8} | {'ADE_lon':>9} {'ADE_lat':>9} | {'RMSE_lon':>9} {'RMSE_lat':>9}")
        print(f"  {'-'*8}-+-{'-'*9}-{'-'*9}-+-{'-'*9}-{'-'*9}")
        for name in _HORIZONS_PRINT:
            ade_lon  = r.get(f'ADE_lon_{name}{sfx}',  float('nan'))
            ade_lat  = r.get(f'ADE_lat_{name}{sfx}',  float('nan'))
            rmse_lon = r.get(f'RMSE_lon_{name}{sfx}', float('nan'))
            rmse_lat = r.get(f'RMSE_lat_{name}{sfx}', float('nan'))
            print(f"  {name:>8} | {ade_lon:9.3f} {ade_lat:9.3f} | {rmse_lon:9.3f} {rmse_lat:9.3f}")
        fde_lon = r.get(f'FDE_lon{sfx}', float('nan'))
        fde_lat = r.get(f'FDE_lat{sfx}', float('nan'))
        print(f"  {'FDE':>8} | {fde_lon:9.3f} {fde_lat:9.3f} |")
print("=" * 100)


# Persist metrics and log to wandb.
mets = {tag: {k: float(v) for k, v in r.items() if not k.startswith('_')}
        for tag, r in test_results.items()}
mets['best_epoch'] = int(_ckpt['epoch']) if isinstance(_ckpt, dict) and 'epoch' in _ckpt else -1
with open(RESULTS_DIR / 'test_metrics.json', 'w') as f:
    json.dump(mets, f, indent=2)
print(f"\nSaved {RESULTS_DIR}/test_metrics.json")


if wandb.run is not None:
    wandb_log = {}
    for tag, r in test_results.items():
        for k, v in r.items():
            if k.startswith('_'):
                continue
            try:
                wandb_log[f'test/{tag}/{k}'] = float(v)
            except (TypeError, ValueError):
                pass
    wandb.log(wandb_log)
    for tag in ('pooled', 'highD', 'exiD'):
        r = test_results[tag]
        wandb.run.summary[f'test/{tag}/acc']      = r['acc']
        wandb.run.summary[f'test/{tag}/F1_macro'] = r['F1_macro']
        wandb.run.summary[f'test/{tag}/ADE_all']  = r['ADE_all']
        wandb.run.summary[f'test/{tag}/RMSE_all'] = r['RMSE_all']
        wandb.run.summary[f'test/{tag}/FDE_all']  = r['FDE_all']
    if USE_WANDB:
        art = wandb.Artifact(f'test_metrics_{RUN_ID}', type='metrics')
        art.add_file(str(RESULTS_DIR / 'test_metrics.json'))
        wandb.log_artifact(art)


# Confusion matrix.
cm = confusion_matrix(labs, preds_np)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_xticklabels(['RLC', 'LK'])
ax.set_yticks([0, 1])
ax.set_yticklabels(['RLC', 'LK'])
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title(f'Confusion Matrix - {MODEL_ID.upper()} [{RUN_ID}] (pooled test)')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=14,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'confusion_matrix_{RUN_ID}.png', dpi=120)
plt.show()
if wandb.run is not None:
    wandb.log({'plots/confusion_matrix': wandb.Image(fig)})


# RMSE as a function of prediction horizon.
def rmse_over_horizon(r):
    sq  = r['_sq']
    pm  = r['_tmask']
    num = (sq * pm).sum(dim=0)
    den = pm.sum(dim=0).clamp(min=1)
    return torch.sqrt(num / den).numpy()


t_axis = np.arange(PRED_FRAMES) / FRAME_RATE

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, tag in zip(axes, ['pooled', 'highD', 'exiD']):
    r  = test_results[tag]
    lb = r['_labels']
    ax.plot(t_axis, rmse_over_horizon(r), color='k', lw=2, label='All')
    if (lb == 0).any():
        r_rlc = {'_sq': r['_sq'][lb == 0], '_tmask': r['_tmask'][lb == 0]}
        ax.plot(t_axis, rmse_over_horizon(r_rlc), color='steelblue', lw=1.6, label='RLC')
    if (lb == 1).any():
        r_lk = {'_sq': r['_sq'][lb == 1], '_tmask': r['_tmask'][lb == 1]}
        ax.plot(t_axis, rmse_over_horizon(r_lk), color='tomato', lw=1.6, label='LK')
    for h_sec in [1, 2, 3, 5]:
        if h_sec <= PRED_FRAMES / FRAME_RATE:
            ax.axvline(h_sec, color='grey', lw=0.8, ls=':', alpha=0.6)
    ax.set_title(f'{tag}')
    ax.set_xlabel('Prediction horizon (s)')
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel('RMSE (m, 2D Euclidean)')
fig.suptitle(f'RMSE vs Prediction Horizon - {MODEL_ID.upper()} [{RUN_ID}]', fontsize=12)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'rmse_vs_horizon_{RUN_ID}.png', dpi=120)
plt.show()
if wandb.run is not None:
    wandb.log({'plots/rmse_vs_horizon': wandb.Image(fig)})


# Best trajectory predictions: 5 RLC + 5 LK, lowest ADE in metres.
model.eval()
all_preds, all_targets = [], []
all_masks, all_labels, all_sids = [], [], []

with torch.no_grad():
    for b in test_loader:
        xo  = b['x_obs'].to(DEVICE).nan_to_num(0.0)
        xs  = b['x_static'].to(DEVICE)
        tm  = b['temporal_mask'].to(DEVICE)
        svm = b['sv_mask'].nan_to_num(0.0).to(DEVICE)
        yt  = b['y_target'].nan_to_num(0.0).to(DEVICE)
        lb  = b['label']

        _, traj_pred = model(xo, xs, tm, svm)

        pred_pos = velocity_to_position(traj_pred)
        tgt_pos  = velocity_to_position(yt)
        pred_mask = tm[:, OBS_FRAMES:]

        all_preds.append(pred_pos.cpu())
        all_targets.append(tgt_pos.cpu())
        all_masks.append(pred_mask.cpu())
        all_labels.append(lb)
        all_sids.extend(b['sample_id'])

preds   = torch.cat(all_preds)
targets = torch.cat(all_targets)
masks   = torch.cat(all_masks)
labels  = torch.cat(all_labels).numpy()

err = ((preds - targets) ** 2).sum(dim=-1).sqrt()
ade = (err * masks).sum(dim=1) / masks.sum(dim=1).clamp(min=1)
ade = ade.numpy()

rlc_idx = np.where(labels == 0)[0]
lk_idx  = np.where(labels == 1)[0]

best_rlc = rlc_idx[np.argsort(ade[rlc_idx])[:5]]
best_lk  = lk_idx[np.argsort(ade[lk_idx])[:5]]

lane_width = 3.5

fig, axes = plt.subplots(2, 5, figsize=(22, 8))
fig.suptitle(f'Trajectory Predictions - {MODEL_ID.upper()} (lowest ADE, pooled test)', fontsize=14)


def plot_one(ax, idx, title_prefix):
    m = masks[idx].bool()
    p = preds[idx][m].numpy()
    t = targets[idx][m].numpy()
    sid = all_sids[idx]

    ax.plot(t[:, 0], t[:, 1], 'b-',  label='GT',   linewidth=2)
    ax.plot(p[:, 0], p[:, 1], 'r--', label='Pred', linewidth=2)
    ax.scatter([0], [0], c='black', s=50, zorder=5, label='cutoff')

    ax.axhline( lane_width / 2, color='green', ls='--', lw=0.8, alpha=0.6, label='Lane boundary')
    ax.axhline(-lane_width / 2, color='green', ls='--', lw=0.8, alpha=0.6)
    ax.axhline(0,               color='grey',  ls=':',  lw=0.5, alpha=0.5)

    ax.set_title(f'{title_prefix}  sid={sid}\nADE={ade[idx]:.2f}m', fontsize=10)
    ax.set_xlabel('Longitudinal (m)')
    ax.set_ylabel('Lateral (m)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='best')


for col, idx in enumerate(best_rlc):
    plot_one(axes[0, col], idx, 'RLC')

for col, idx in enumerate(best_lk):
    plot_one(axes[1, col], idx, 'LK')

plt.tight_layout()
plt.savefig(RESULTS_DIR / f'best_trajectories_{RUN_ID}.png', dpi=120, bbox_inches='tight')
if wandb.run is not None:
    wandb.log({'plots/trajectory_predictions': wandb.Image(fig)})
plt.show()

print(f"Best RLC ADE: {ade[best_rlc].mean():.3f}m  "
      f"(range: {ade[best_rlc].min():.3f} - {ade[best_rlc].max():.3f})")
print(f"Best LK  ADE: {ade[best_lk].mean():.3f}m  "
      f"(range: {ade[best_lk].min():.3f} - {ade[best_lk].max():.3f})")


# Per-sample error distributions.
ade_np  = res['_ade'].numpy()
fde_np  = res['_fde'].numpy()
rmse_np = res['_rmse'].numpy()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, vals, title in [(axes[0], ade_np,  'ADE per Sample (m)'),
                         (axes[1], fde_np,  'FDE per Sample (m)'),
                         (axes[2], rmse_np, 'RMSE per Sample (m)')]:
    for cls, color, nm in [(0, 'steelblue', 'RLC'), (1, 'tomato', 'LK')]:
        ax.hist(vals[labs == cls], bins=40, alpha=0.6, color=color, density=True, label=nm)
    ax.set_title(title)
    ax.set_xlabel('Error (m)')
    ax.legend()
    ax.grid(alpha=0.3)
fig.suptitle(f'Error Distributions - {MODEL_ID.upper()} [{RUN_ID}] (pooled test, 2D Euclidean)', fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'error_distributions_{RUN_ID}.png', dpi=120)
plt.show()
if wandb.run is not None:
    wandb.log({'plots/error_distributions': wandb.Image(fig)})


# Aggregate GAT attention over the test set. For every (sample, frame)
# we run the attention layer and collect per-SV probabilities, masked
# by SV presence. We then plot the mean attention timeline split by
# class, and print a tabular summary.
SV_NAMES = ['HV', 'TVM', 'PVM', 'PVH']


@torch.no_grad()
def gat_attention_batch(x_obs_batch, sv_mask_batch):
    B, T, _ = x_obs_batch.shape
    x  = x_obs_batch.to(DEVICE)
    sp = sv_mask_batch.to(DEVICE)

    mv_seq = x[:, :, :N_MV_EGO]
    sv_seq = x[:, :, N_MV_EGO:].reshape(B, T, N_SV, N_SV_FEAT)

    mv_flat = mv_seq.reshape(B * T, N_MV_EGO)
    sv_flat = sv_seq.reshape(B * T, N_SV, N_SV_FEAT)
    pr_flat = sp.reshape(B * T, N_SV)

    gat = model.encoder.gat
    H, D = gat.n_heads, gat.head_dim
    sv_clean = sv_flat * pr_flat.unsqueeze(-1)

    q = gat.W_q(mv_flat).view(B * T, H, D)
    k = gat.W_k(sv_clean).view(B * T, N_SV, H, D).permute(0, 2, 1, 3)
    scores = torch.einsum('bhd,bhnd->bhn', q, k) / gat.scale
    mask = (pr_flat < 0.5).unsqueeze(1)
    scores = scores.masked_fill(mask, float('-inf'))
    all_absent = mask.all(dim=-1, keepdim=True)
    scores = scores.masked_fill(all_absent.expand_as(scores), 0.0)
    attn = torch.softmax(scores, dim=-1).mean(dim=1)
    return (attn.reshape(B, T, N_SV).cpu().numpy(),
            pr_flat.reshape(B, T, N_SV).cpu().numpy())


model.eval()
all_attn, all_pres, all_labels = [], [], []
for _b in test_loader:
    xo  = _b['x_obs'].nan_to_num(0.0)
    svm = _b['sv_mask'].nan_to_num(0.0)[:, :OBS_FRAMES, :]
    a, p = gat_attention_batch(xo, svm)
    all_attn.append(a)
    all_pres.append(p)
    all_labels.append(_b['label'].numpy())

all_attn   = np.concatenate(all_attn,   axis=0)
all_pres   = np.concatenate(all_pres,   axis=0)
all_labels = np.concatenate(all_labels, axis=0)
print(f"Collected attention for {all_attn.shape[0]} test samples, "
      f"T_obs={all_attn.shape[1]}, N_SV={all_attn.shape[2]}")

# Mask attention where the SV was absent (softmax otherwise pushes mass
# to whatever SV happens to be present, which biases the comparison).
masked_attn = np.where(all_pres > 0.5, all_attn, np.nan)


def _mean_over_pres(a):
    mu = np.nanmean(a, axis=0)
    n  = (~np.isnan(a)).sum(axis=0)
    return mu, n


t_obs = np.arange(OBS_FRAMES) / FRAME_RATE

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
COLORS = {'HV': 'tab:blue', 'TVM': 'tab:orange', 'PVM': 'tab:green', 'PVH': 'tab:red'}

mu, n = _mean_over_pres(masked_attn)
ax = axes[0]
for si, name in enumerate(SV_NAMES):
    ax.plot(t_obs, mu[:, si], label=f'{name}  (n_avg={int(np.nanmean(n[:, si]))})',
            color=COLORS[name], linewidth=2)
ax.set_xlabel('Observation time (s)')
ax.set_ylabel('Mean attention weight (across present samples)')
ax.set_title(f'Pooled  (N={len(all_attn)})')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

for ax, cls, cls_name in [(axes[1], 0, 'RLC'), (axes[2], 1, 'LK')]:
    sel = (all_labels == cls)
    if not sel.any():
        ax.set_title(f'{cls_name}  (no samples)')
        ax.axis('off')
        continue
    mu, n = _mean_over_pres(masked_attn[sel])
    for si, name in enumerate(SV_NAMES):
        ax.plot(t_obs, mu[:, si], label=f'{name}  (n_avg={int(np.nanmean(n[:, si]))})',
                color=COLORS[name], linewidth=2)
    ax.set_xlabel('Observation time (s)')
    ax.set_title(f'{cls_name}  (N={int(sel.sum())})')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle(f'GAT attention over the 3s observation window - {RUN_ID}')
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'attention_avg_3s_{RUN_ID}.png', dpi=120)
plt.show()


print("\nMean attention over the full 3s window (averaged across present-sample frames):")
hdr = f"{'class':>8}  " + "  ".join(f'{nm:>8}' for nm in SV_NAMES)
print(hdr)
print('-' * len(hdr))
for tag, sel in [('pooled', np.ones_like(all_labels, dtype=bool)),
                  ('RLC',    all_labels == 0),
                  ('LK',     all_labels == 1)]:
    if not sel.any():
        print(f"{tag:>8}  (none)")
        continue
    sub = masked_attn[sel]
    means = np.nanmean(sub, axis=(0, 1))
    print(f"{tag:>8}  " + "  ".join(f'{m:8.3f}' for m in means))


# Persist per-sample 2D predictions for downstream comparison.
to_save = {}
for tag, r in test_results.items():
    to_save[tag] = {
        'sample_ids':        r['_sids'].tolist(),
        'true_labels':       r['_labels'].tolist(),
        'pred_labels':       r['_preds'].tolist(),
        'pred_probs':        r['_probs'].tolist(),
        'true_trajectories': r['_target'].tolist(),
        'pred_trajectories': r['_traj'].tolist(),
        'ade_per_sample':    r['_ade'].tolist(),
        'fde_per_sample':    r['_fde'].tolist(),
        'rmse_per_sample':   r['_rmse'].tolist(),
    }
torch.save(to_save, MODELS_DIR / f'test_results_{RUN_ID}.pt')
print(f"Saved {MODELS_DIR}/test_results_{RUN_ID}.pt  (datasets: {list(to_save.keys())})")


# Close wandb run.
if wandb.run is not None:
    wandb.finish()
