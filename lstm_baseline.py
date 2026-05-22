"""
Bidirectional LSTM baseline for lane-change intention + trajectory.

Reads the windowed datasets produced by preprocessing_pipeline.py, trains a
multi-task model that jointly classifies the maneuver (LC vs LK) and predicts
the MV's future 2D velocity, and writes training curves, per-test-set metrics,
and per-sample predictions to ./results/<model_id>/.

Set MODEL_ID below before running.
"""

import copy
import json
import pickle
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score,
                              precision_recall_fscore_support, roc_auc_score)
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


# Run config. Change MODEL_ID to pick which preprocessed split to train on.
MODEL_ID = 'm3'
_VALID_MODEL_IDS = ('m1', 'm2', 'm3', 'm_sliding',
                    'm1_p2', 'm2_p2', 'm3_p2', 'm_sliding_p2',
                    'm_anticipate', 'm_sliding_p2cut')
assert MODEL_ID in _VALID_MODEL_IDS, \
    f"MODEL_ID must be one of {_VALID_MODEL_IDS} (got {MODEL_ID})"


# Path resolution. On Colab, mount Drive so checkpoints survive across VMs.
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

PROCESSED_DIR = BASE_DIR / 'processed' / MODEL_ID
MODELS_DIR    = BASE_DIR / 'models'    / MODEL_ID
RESULTS_DIR   = BASE_DIR / 'results'   / MODEL_ID
for d in [MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# Dataset dimensions come straight from the preprocessing config.
with open(PROCESSED_DIR / 'model_config.json') as f:
    _cfg = json.load(f)

OBS_FRAMES  = _cfg['OBS_FRAMES']
PRED_FRAMES = _cfg['PRED_FRAMES']
N_FEATURES  = _cfg['n_features']
N_STATIC    = _cfg['n_static']
FRAME_RATE  = 25
N_CLASSES   = 2
N_OUT_DIMS  = 2


# Per-model hyperparameters. Variants reuse m2 unless explicitly overridden.
_HP = {
    'm2': dict(HIDDEN_SIZE=128, NUM_LAYERS=2, DROPOUT=0.2, STATIC_EMBED_DIM=32,
               BATCH_SIZE=512, LEARNING_RATE=1e-3, WEIGHT_DECAY=1e-4,
               NUM_EPOCHS=100, PATIENCE=15, ALPHA=0.1, GRAD_CLIP=1.0),
    'm3': dict(HIDDEN_SIZE=128, NUM_LAYERS=2, DROPOUT=0.2, STATIC_EMBED_DIM=32,
               BATCH_SIZE=64,  LEARNING_RATE=1e-3, WEIGHT_DECAY=1e-4,
               NUM_EPOCHS=100, PATIENCE=15, ALPHA=0.3, GRAD_CLIP=1.0),
}
for _mid in _VALID_MODEL_IDS:
    _HP.setdefault(_mid, _HP['m2'])
hp = _HP[MODEL_ID]

HIDDEN_SIZE      = hp['HIDDEN_SIZE']
NUM_LAYERS       = hp['NUM_LAYERS']
DROPOUT          = hp['DROPOUT']
STATIC_EMBED_DIM = hp['STATIC_EMBED_DIM']
BATCH_SIZE       = hp['BATCH_SIZE']
LEARNING_RATE    = hp['LEARNING_RATE']
WEIGHT_DECAY     = hp['WEIGHT_DECAY']
NUM_EPOCHS       = hp['NUM_EPOCHS']
PATIENCE         = hp['PATIENCE']
ALPHA            = hp['ALPHA']
GRAD_CLIP        = hp['GRAD_CLIP']

# Bigger batch fits comfortably on a GPU.
if torch.cuda.is_available():
    BATCH_SIZE = 512


# Horizon constants for the trajectory metrics.
H_1s   = min(  FRAME_RATE, PRED_FRAMES)
H_2s   = min(2*FRAME_RATE, PRED_FRAMES)
H_3s   = min(3*FRAME_RATE, PRED_FRAMES)
H_5s   = min(5*FRAME_RATE, PRED_FRAMES)
H_FULL = PRED_FRAMES


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')


print(f"Model       : {MODEL_ID.upper()}  cutoff={_cfg['cutoff_mode']}")
print(f"Environment : {'Colab' if ON_COLAB else 'local'}   BASE_DIR={BASE_DIR}")
print(f"Device      : {DEVICE}")
print(f"Obs={OBS_FRAMES}f  Pred={PRED_FRAMES}f  Features={N_FEATURES}  Static={N_STATIC}")
print(f"Target dims : {N_OUT_DIMS}  (col0=x_disp, col1=y_disp)")
print(f"Hidden={HIDDEN_SIZE}  Layers={NUM_LAYERS}  LR={LEARNING_RATE}  BS={BATCH_SIZE}  Alpha={ALPHA}")
print(f"Horizons    : 1s={H_1s}f  2s={H_2s}f  3s={H_3s}f  5s={H_5s}f  full={H_FULL}f")


# Dataset wrapper accepting either a list of dicts, a dict-like with .samples,
# or a torch Dataset. Conversions happen lazily in __getitem__.

class LaneChangeDataset(Dataset):
    def __init__(self, data):
        if hasattr(data, 'samples'):
            self.data = data.samples
        elif isinstance(data, list):
            self.data = data
        else:
            self.data = [data[i] for i in range(len(data))]

    def __len__(self):
        return len(self.data)

    def _t(self, v, dtype):
        if isinstance(v, torch.Tensor):
            return v.to(dtype)
        arr = np.array(v, dtype=np.float32 if dtype == torch.float32 else np.int64)
        return torch.tensor(arr, dtype=dtype)

    def __getitem__(self, idx):
        s = self.data[idx]
        g = lambda k, dt: self._t(s[k] if isinstance(s, dict) else getattr(s, k), dt)
        return {
            'x_obs':         g('x_obs',         torch.float32),
            'x_static':      g('x_static',      torch.float32),
            'temporal_mask': g('temporal_mask',  torch.float32),
            'sv_mask':       g('sv_mask',        torch.float32),
            'y_target':      g('y_target',       torch.float32),
            'label':         g('label',          torch.long),
            'sample_id':     g('sample_id',      torch.long),
        }


def load_split(path):
    """Load a split saved by preprocessing_pipeline.py. Prefers chunk files
    (`<split>_dataset_chunkNNN.pt`) over a single `<split>_dataset.pt`."""
    p = Path(path)
    chunks = sorted(p.parent.glob(f'{p.stem}_chunk*.pt'))
    if chunks:
        merged = []
        for c in chunks:
            obj = torch.load(c, map_location='cpu', weights_only=False)
            merged.extend(obj.samples if hasattr(obj, 'samples') else
                          (obj.data if hasattr(obj, 'data') else list(obj)))
        print(f'  Loaded {len(chunks)} chunks -> {len(merged)} samples from {p.stem}')
        return LaneChangeDataset(merged)
    obj = torch.load(p, map_location='cpu', weights_only=False)
    return LaneChangeDataset(obj)


# Dataset-filter ablation. None -> pooled (default). 'highD' or 'exiD' trains
# only on one dataset; test sets stay pooled and per-dataset regardless.
TRAIN_DATASET_FILTER = None


def filter_by_dataset(ds, dataset_tag):
    if dataset_tag is None:
        return ds
    filtered = [s for s in ds.data if s['dataset'] == dataset_tag]
    print(f"  Filtered to '{dataset_tag}': {len(ds.data)} -> {len(filtered)} samples")
    return LaneChangeDataset(filtered)


print(f"Loading datasets from {PROCESSED_DIR} ...")
print(f"TRAIN_DATASET_FILTER = {TRAIN_DATASET_FILTER!r}")

train_ds = filter_by_dataset(load_split(PROCESSED_DIR / 'train_dataset.pt'),
                              TRAIN_DATASET_FILTER)
val_ds   = filter_by_dataset(load_split(PROCESSED_DIR / 'val_dataset.pt'),
                              TRAIN_DATASET_FILTER)
test_ds        = load_split(PROCESSED_DIR / 'test_dataset.pt')
test_ds_highD  = load_split(PROCESSED_DIR / 'test_dataset_highD.pt')
test_ds_exiD   = load_split(PROCESSED_DIR / 'test_dataset_exiD.pt')

# Namespace output directories by filter so ablations don't overwrite each other.
if TRAIN_DATASET_FILTER is not None:
    MODEL_ID    = f"{MODEL_ID}_{TRAIN_DATASET_FILTER}only"
    MODELS_DIR  = BASE_DIR / 'models'  / MODEL_ID
    RESULTS_DIR = BASE_DIR / 'results' / MODEL_ID
    for d in [MODELS_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"  Output directories updated: {MODELS_DIR}, {RESULTS_DIR}")


pin = (DEVICE.type == 'cuda')
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          drop_last=True, num_workers=0, pin_memory=pin)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=pin)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


for name, ds in [('train',          train_ds),
                  ('val',            val_ds),
                  ('test (pooled)',  test_ds),
                  ('test highD',     test_ds_highD),
                  ('test exiD',      test_ds_exiD)]:
    labels = [int(ds[i]['label']) for i in range(len(ds))]
    print(f"  {name:16s}: {len(ds):5d} samples  (RLC={labels.count(0)}, LK={labels.count(1)})")


# Target scaler. y_target was z-scored on the training split by the
# preprocessor. We unscale plus integrate to recover positions in metres.
with open(PROCESSED_DIR / 'scaler_target.pkl', 'rb') as _f:
    _st_dict = pickle.load(_f)
TARGET_SCALER = _st_dict['scaler']
TGT_MEAN_T  = torch.tensor(TARGET_SCALER.mean_,  dtype=torch.float32)
TGT_SCALE_T = torch.tensor(TARGET_SCALER.scale_, dtype=torch.float32)
print(f"y_target scaler (velocity, m/s):  "
      f"mean={TARGET_SCALER.mean_.round(3).tolist()}  "
      f"scale={TARGET_SCALER.scale_.round(3).tolist()}")


def velocity_to_position(vel_scaled, mean_t=TGT_MEAN_T, scale_t=TGT_SCALE_T,
                         frame_rate=FRAME_RATE):
    """Z-scored velocity (B, T, 2) -> cumulative displacement (B, T, 2) in metres.

    Padded frames passed in as zeros contribute mean/fps per step and are
    masked out of metrics downstream.
    """
    mean_t  = mean_t.to(vel_scaled.device)
    scale_t = scale_t.to(vel_scaled.device)
    vel_ms  = vel_scaled * scale_t + mean_t
    return torch.cumsum(vel_ms, dim=1) / frame_rate


# Quick batch shape check before instantiating the model.
batch = next(iter(train_loader))
print("Batch shapes:")
for k, v in batch.items():
    print(f"  {k:16s}: {tuple(v.shape)}")
assert batch['y_target'].shape[-1] == N_OUT_DIMS, (
    f"Expected last dim of y_target == {N_OUT_DIMS}, got {batch['y_target'].shape}. "
    "Re-run preprocessing_pipeline.py to regenerate 2D targets."
)


# Model components.

class LSTMEncoder(nn.Module):
    """Bidirectional LSTM over the obs window. Returns the concatenated
    forward and backward last-layer hidden states."""

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        context = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        return self.drop(context)


class StaticMLP(nn.Module):
    def __init__(self, input_size, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, embed_dim * 2), nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),  nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class IntentionHead(nn.Module):
    def __init__(self, input_size, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),         nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class TrajectoryDecoder(nn.Module):
    """Non-autoregressive LSTM decoder with a learned step embedding.

    Per-step input is [context | class_probs | step_emb[t]]. Outputs are
    per-step scaled velocity, matching the preprocessor's y_target format.
    """
    STEP_EMB_DIM = 16

    def __init__(self, context_size, hidden_size, num_layers, pred_frames, dropout):
        super().__init__()
        self.pred_frames = pred_frames
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        dec_input_size   = context_size + N_CLASSES + self.STEP_EMB_DIM
        self.step_emb = nn.Embedding(pred_frames, self.STEP_EMB_DIM)
        self.init_h   = nn.Linear(context_size, hidden_size * num_layers)
        self.init_c   = nn.Linear(context_size, hidden_size * num_layers)
        self.lstm     = nn.LSTM(dec_input_size, hidden_size, num_layers,
                                batch_first=True,
                                dropout=dropout if num_layers > 1 else 0.0)
        self.out_proj = nn.Linear(hidden_size, N_OUT_DIMS)
        self.drop     = nn.Dropout(dropout)

    def forward(self, context, class_probs):
        B = context.size(0)
        T = self.pred_frames
        device = context.device

        h0 = self.init_h(context).view(B, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()
        c0 = self.init_c(context).view(B, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()

        ctx_cls = torch.cat([context, class_probs], dim=-1).unsqueeze(1).expand(-1, T, -1)
        steps   = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        step_e  = self.step_emb(steps)
        step_in = torch.cat([ctx_cls, step_e], dim=-1).contiguous()

        out, _  = self.lstm(step_in, (h0, c0))
        return self.out_proj(self.drop(out))


class MultiTaskLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        enc_out = HIDDEN_SIZE * 2
        fused   = enc_out + STATIC_EMBED_DIM
        self.obs_frames  = OBS_FRAMES
        self.encoder     = LSTMEncoder(N_FEATURES, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
        self.static_mlp  = StaticMLP(N_STATIC, STATIC_EMBED_DIM)
        self.intent_head = IntentionHead(fused, N_CLASSES, dropout=0.3)
        self.traj_dec    = TrajectoryDecoder(fused, HIDDEN_SIZE, NUM_LAYERS, PRED_FRAMES, DROPOUT)

    def forward(self, x_obs, x_static, temporal_mask):
        lengths     = temporal_mask[:, :self.obs_frames].sum(dim=1).long().clamp(min=1)
        ctx_enc     = self.encoder(x_obs, lengths)
        ctx_st      = self.static_mlp(x_static)
        ctx         = torch.cat([ctx_enc, ctx_st], dim=-1)
        logits      = self.intent_head(ctx)
        class_probs = torch.softmax(logits, dim=-1).detach()
        traj        = self.traj_dec(ctx, class_probs)
        return logits, traj


def build_model():
    return MultiTaskLSTM().to(DEVICE)


_mdl = build_model()
print(f"Model {MODEL_ID.upper()} - total params: {sum(p.numel() for p in _mdl.parameters()):,}")

with torch.no_grad():
    lo, tr = _mdl(
        torch.randn(4, OBS_FRAMES, N_FEATURES).to(DEVICE),
        torch.randn(4, N_STATIC).to(DEVICE),
        torch.ones(4, OBS_FRAMES + PRED_FRAMES).to(DEVICE),
    )
print(f"logits: {tuple(lo.shape)}  traj: {tuple(tr.shape)}  (expect (..., {PRED_FRAMES}, {N_OUT_DIMS}))")
del _mdl


# Loss + metric helpers.

def compute_loss(logits, traj_pred, labels, y_target, tmask):
    """Cross-entropy on classification + SmoothL1 on per-step velocity.

    Both traj_pred and y_target live in scaled-velocity (z-scored) space,
    so the loss does not need per-axis re-weighting.
    """
    loss_cls  = F.cross_entropy(logits, labels)
    pred_mask = tmask[:, OBS_FRAMES:]
    y_safe    = y_target.nan_to_num(0.0)

    per_elem  = F.smooth_l1_loss(traj_pred, y_safe, reduction='none', beta=1.0)
    per_step  = per_elem.sum(dim=-1)
    loss_traj = (per_step * pred_mask).sum() / pred_mask.sum().clamp(min=1.0)
    return ALPHA * loss_cls + (1 - ALPHA) * loss_traj, loss_cls, loss_traj


def per_sample_traj_errors(y_pred, y_target, pred_mask):
    """Per-sample 2D Euclidean and per-axis trajectory errors."""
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


def train_epoch(model, loader, opt):
    model.train()
    tot = {'t': 0.0, 'c': 0.0, 'r': 0.0}
    n = 0
    for b in loader:
        xo = b['x_obs'].to(DEVICE).nan_to_num(0.0)
        xs = b['x_static'].to(DEVICE)
        tm = b['temporal_mask'].to(DEVICE)
        yt = b['y_target'].to(DEVICE)
        lb = b['label'].to(DEVICE)
        opt.zero_grad()
        lo, tr = model(xo, xs, tm)
        loss, lc, lt = compute_loss(lo, tr, lb, yt, tm)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        bs = xo.size(0)
        tot['t'] += loss.item() * bs
        tot['c'] += lc.item()   * bs
        tot['r'] += lt.item()   * bs
        n        += bs
    return {k: v / n for k, v in tot.items()}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    tot = {'t': 0.0, 'c': 0.0, 'r': 0.0}
    n = 0
    AL, AA, AT, AY, AM, AS = [], [], [], [], [], []
    for b in loader:
        xo = b['x_obs'].to(DEVICE).nan_to_num(0.0)
        xs = b['x_static'].to(DEVICE)
        tm = b['temporal_mask'].to(DEVICE)
        yt = b['y_target'].to(DEVICE)
        lb = b['label'].to(DEVICE)
        lo, tr = model(xo, xs, tm)
        loss, lc, lt = compute_loss(lo, tr, lb, yt, tm)
        bs = xo.size(0)
        tot['t'] += loss.item() * bs
        tot['c'] += lc.item()   * bs
        tot['r'] += lt.item()   * bs
        n        += bs
        AL.append(lo.cpu())
        AA.append(lb.cpu())
        AT.append(tr.cpu())
        AY.append(yt.cpu())
        AM.append(tm.cpu())
        AS.append(b['sample_id'].cpu())

    AL = torch.cat(AL)
    AA = torch.cat(AA)
    AT = torch.cat(AT)
    AY = torch.cat(AY)
    AM = torch.cat(AM)
    AS = torch.cat(AS)
    preds = AL.argmax(dim=1)
    probs = torch.softmax(AL, dim=1)

    # Velocity outputs are unscaled and integrated to position for ADE/FDE/RMSE.
    AT_pos = velocity_to_position(AT)
    AY_pos = velocity_to_position(AY.nan_to_num(0.0))

    cls_mets  = classification_metrics(AA.numpy(), preds.numpy(), probs.numpy())
    pm        = AM[:, OBS_FRAMES:]
    errs      = per_sample_traj_errors(AT_pos, AY_pos, pm)
    traj_mets = traj_metrics_at_horizons(errs, AA)

    return {
        **{f'loss_{k}': v / n for k, v in tot.items()},
        **cls_mets, **traj_mets,
        '_logits': AL, '_probs': probs, '_labels': AA, '_preds': preds,
        '_traj':       AT_pos, '_target':     AY_pos,
        '_traj_vel':   AT,     '_target_vel': AY,
        '_tmask': pm, '_sids': AS,
        '_ade': errs['ade'], '_fde': errs['fde'], '_rmse': errs['rmse'],
        '_err': errs['_err'], '_sq': errs['_sq'],
    }


print("Training utilities ready.")


def _make_loader(ds, shuffle, drop_last=False):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=drop_last,
                      num_workers=0, pin_memory=pin)


def train_model(model, tr_loader, va_loader, *,
                num_epochs=NUM_EPOCHS, patience=PATIENCE,
                lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                ckpt_path=None, verbose=True):
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=7)

    hist = {k: [] for k in ['tr_t', 'tr_c', 'tr_r', 'va_t', 'va_c', 'va_r',
                              'va_acc', 'va_ade', 'lr']}
    best_loss    = float('inf')
    best_ep      = 0
    patience_cnt = 0
    best_state   = None

    if verbose:
        print(f"{'Ep':>4}  {'TrLoss':>8}  {'VaLoss':>8}  {'VaCls':>7}  {'VaTrj':>7}  "
              f"{'Acc':>6}  {'ADE':>6}  {'LR':>8}")
        print("-" * 72)

    t0 = time.time()
    for ep in range(1, num_epochs + 1):
        tr = train_epoch(model, tr_loader, opt)
        va = evaluate(model, va_loader)
        lr_now = opt.param_groups[0]['lr']
        sched.step(va['loss_t'])

        hist['tr_t'].append(tr['t'])
        hist['tr_c'].append(tr['c'])
        hist['tr_r'].append(tr['r'])
        hist['va_t'].append(va['loss_t'])
        hist['va_c'].append(va['loss_c'])
        hist['va_r'].append(va['loss_r'])
        hist['va_acc'].append(va['acc'])
        hist['va_ade'].append(va['ADE_all'])
        hist['lr'].append(lr_now)

        if verbose:
            print(f"{ep:4d}  {tr['t']:8.4f}  {va['loss_t']:8.4f}  "
                  f"{va['loss_c']:7.4f}  {va['loss_r']:7.4f}  "
                  f"{va['acc']:6.3f}  {va['ADE_all']:6.3f}  {lr_now:.2e}")

        if va['loss_t'] < best_loss:
            best_loss    = va['loss_t']
            best_ep      = ep
            patience_cnt = 0
            best_state   = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path is not None:
                torch.save({'epoch': ep,
                            'model_state': best_state,
                            'opt_state':   opt.state_dict(),
                            'val_loss':    best_loss}, ckpt_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                if verbose:
                    print(f"\nEarly stopping at epoch {ep}. Best: {best_ep}")
                break

    if verbose:
        print(f"\nDone in {(time.time()-t0)/60:.1f} min  |  best epoch {best_ep}  val_loss {best_loss:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_ep, best_loss


# Train.
model = build_model()
ckpt_path = MODELS_DIR / f'best_model_{MODEL_ID}.pt'
model, hist, best_ep, best_loss = train_model(model, train_loader, val_loader, ckpt_path=ckpt_path)
with open(RESULTS_DIR / f'training_history_{MODEL_ID}.json', 'w') as f:
    json.dump(hist, f, indent=2)


# Training curves.
eps = range(1, len(hist['tr_t']) + 1)
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
specs = [
    (axes[0, 0], 'tr_t', 'va_t', 'Total Loss'),
    (axes[0, 1], 'tr_c', 'va_c', 'Classification Loss'),
    (axes[0, 2], 'tr_r', 'va_r', 'Trajectory Loss (2D MSE)'),
]
for ax, tk, vk, title in specs:
    ax.plot(eps, hist[tk], label='train')
    ax.plot(eps, hist[vk], label='val')
    ax.axvline(best_ep, color='r', ls='--', lw=1, label=f'best={best_ep}')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlabel('Epoch')

axes[1, 0].plot(eps, hist['va_acc']); axes[1, 0].set_title('Val Accuracy')
axes[1, 1].plot(eps, hist['va_ade']); axes[1, 1].set_title('Val ADE 2D (m)')
axes[1, 2].semilogy(eps, hist['lr']); axes[1, 2].set_title('Learning Rate')
for ax in axes[1]:
    ax.grid(alpha=0.3)
    ax.set_xlabel('Epoch')

fig.suptitle('Training History', fontsize=13)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'training_curves_{MODEL_ID}.png', dpi=120)
plt.show()


# Reload best checkpoint and evaluate on every test set.
ckpt = torch.load(MODELS_DIR / f'best_model_{MODEL_ID}.pt',
                  map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt['model_state'])
print(f"Loaded best model from epoch {ckpt['epoch']}  (val_loss={ckpt['val_loss']:.4f})")

test_results = {}
for tag, tds in [('pooled', test_ds), ('highD', test_ds_highD), ('exiD', test_ds_exiD)]:
    test_results[tag] = evaluate(model, _make_loader(tds, shuffle=False))
    print(f"Evaluated test [{tag}]: {len(tds)} samples")

res = test_results['pooled']

labs     = res['_labels'].numpy()
preds_np = res['_preds'].numpy()
probs    = res['_probs'].numpy()


print("\n" + "=" * 72)
print(" Classification report (pooled test)")
print("=" * 72)
print(classification_report(labs, preds_np, target_names=['RLC', 'LK'], digits=3))
print(f" Accuracy : {res['acc']:.4f}    F1 macro : {res['F1_macro']:.4f}    ROC-AUC : {res['ROC_AUC']:.4f}")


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


# Trajectory (2D Euclidean) per dataset and scenario.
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


# Persist metrics.
mets = {tag: {k: float(v) for k, v in r.items() if not k.startswith('_')}
        for tag, r in test_results.items()}
mets['best_epoch'] = int(ckpt['epoch'])
with open(RESULTS_DIR / 'test_metrics.json', 'w') as f:
    json.dump(mets, f, indent=2)
print(f"\nSaved {RESULTS_DIR}/test_metrics.json")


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
ax.set_title(f'Confusion Matrix - {MODEL_ID.upper()} (pooled test)')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=14,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'confusion_matrix_{MODEL_ID}.png', dpi=120)
plt.show()


# Predicted vs actual trajectories, bird's-eye view.
# Picks the N RLC + N LK samples with the lowest per-sample ADE@3s so the
# rendered predictions are representative of the model's best behaviour.
with open(PROCESSED_DIR / 'scaler_frame.pkl', 'rb') as _f:
    _sf = pickle.load(_f)
_lw_idx   = _sf['feature_names'].index('mv_laneWidth')
_lw_mean  = _sf['scaler'].mean_[_lw_idx]
_lw_scale = _sf['scaler'].scale_[_lw_idx]

_sid_to_sample = {int(s['sample_id']): s for s in test_ds.data}


def get_lanewidth(sid):
    s = _sid_to_sample.get(int(sid))
    if s is None:
        return 3.7
    xo   = np.array(s['x_obs'])
    vals = xo[:, _lw_idx]
    vals = vals[~np.isnan(vals)]
    lw_scaled = float(vals.mean()) if len(vals) > 0 else 0.0
    return float(lw_scaled * _lw_scale + _lw_mean)


N_PER_CLASS = 5
ADE_HORIZON = min(3 * FRAME_RATE, PRED_FRAMES)

traj_pred_np = res['_traj'].numpy()
traj_tgt_np  = res['_target'].numpy()
sids_np      = res['_sids'].numpy()
pmask_np     = res['_tmask'].numpy()

diff   = traj_pred_np[:, :ADE_HORIZON] - traj_tgt_np[:, :ADE_HORIZON]
err    = np.sqrt((diff ** 2).sum(axis=-1))
m_sub  = pmask_np[:, :ADE_HORIZON]
denom  = np.clip(m_sub.sum(axis=1), 1, None)
ade3s  = (err * m_sub).sum(axis=1) / denom


def pick_best(cls, n=N_PER_CLASS):
    idx_in_cls = np.where(labs == cls)[0]
    if len(idx_in_cls) == 0:
        return np.array([], dtype=int)
    order = idx_in_cls[np.argsort(ade3s[idx_in_cls])]
    return order[:min(n, len(order))]


rlc_i = pick_best(0)
lk_i  = pick_best(1)
ncols = max(len(rlc_i), len(lk_i), 1)
fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 7))
if axes.ndim == 1:
    axes = axes.reshape(2, -1)

for row, (grp, name) in enumerate([(rlc_i, 'RLC'), (lk_i, 'LK')]):
    for col, i in enumerate(grp):
        ax   = axes[row, col]
        real = pmask_np[i].astype(bool)
        lw   = get_lanewidth(sids_np[i])

        gx = traj_tgt_np[i, real, 0]
        gy = traj_tgt_np[i, real, 1]
        px = traj_pred_np[i, real, 0]
        py = traj_pred_np[i, real, 1]

        ax.plot(gx, gy, 'b-',  lw=2, label='GT')
        ax.plot(px, py, 'r--', lw=2, label='Pred')
        ax.scatter([0], [0], c='k', s=40, zorder=5, label='cutoff')
        ax.axhline( lw / 2, color='green', lw=1.0, ls='--', alpha=0.7, label='Lane boundary')
        ax.axhline(-lw / 2, color='green', lw=1.0, ls='--', alpha=0.7)
        ax.axhline(0,       color='grey',  lw=0.6, ls=':',  alpha=0.6)

        if name == 'LK':
            ax.set_ylim(-lw / 2 * 1.2, lw / 2 * 1.2)
        else:
            all_y = np.concatenate([gy, py])
            all_y = all_y[~np.isnan(all_y)]
            margin = lw * 0.15
            ymin = min(all_y.min(), -lw / 2) - margin
            ymax = max(all_y.max(),  lw / 2) + margin
            ax.set_ylim(ymin, ymax)

        pc     = 'RLC' if preds_np[i] == 0 else 'LK'
        n_real = real.sum()
        ax.set_title(f"SID={sids_np[i]}  ADE@3s={ade3s[i]:.2f}m\n"
                      f"true={name} pred={pc}  ({n_real/FRAME_RATE:.1f}s)", fontsize=8)
        ax.set_xlabel('Longitudinal disp (m)')
        if col == 0:
            ax.set_ylabel('Lateral disp (m)')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    for col in range(len(grp), ncols):
        axes[row, col].set_visible(False)

fig.suptitle(f"Predicted vs Actual - {MODEL_ID.upper()}  "
             f"(pooled test, best {N_PER_CLASS}/class by ADE@3s)", fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'trajectories_best_{MODEL_ID}.png', dpi=120)
plt.show()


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
fig.suptitle(f'Error Distributions - {MODEL_ID.upper()} (pooled test, 2D Euclidean)', fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'error_distributions_{MODEL_ID}.png', dpi=120)
plt.show()


# RMSE as a function of prediction horizon.
def rmse_over_horizon(r):
    sq = r['_sq']
    pm = r['_tmask']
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
fig.suptitle(f'RMSE vs Prediction Horizon - {MODEL_ID.upper()}', fontsize=12)
plt.tight_layout()
plt.savefig(RESULTS_DIR / f'rmse_vs_horizon_{MODEL_ID}.png', dpi=120)
plt.show()


# Persist per-sample predictions for downstream comparison.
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
torch.save(to_save, MODELS_DIR / 'test_results.pt')
print(f"Saved {MODELS_DIR}/test_results.pt  (datasets: {list(to_save.keys())})")


# Short text summary.
print("=" * 60)
print(f" Model summary - {MODEL_ID.upper()}")
print("=" * 60)
print(f" Params       : {sum(p.numel() for p in model.parameters()):,}")
print(f" Filter       : {TRAIN_DATASET_FILTER}")
print(f" Best epoch   : {ckpt['epoch']}  (val_loss={ckpt['val_loss']:.4f})")

for tag in ['pooled', 'highD', 'exiD']:
    r = test_results[tag]
    print(f"\n [{tag}]")
    print(f"   Accuracy  : {r['acc']:.4f}     F1 macro : {r['F1_macro']:.4f}     ROC-AUC : {r['ROC_AUC']:.4f}")
    print(f"   F1 RLC    : {r['F1_RLC']:.4f}     F1 LK    : {r['F1_LK']:.4f}")
    print(f"   ADE all   : {r['ADE_all']:.3f} m     FDE all  : {r['FDE_all']:.3f} m")
    print(f"   RMSE @1s  : {r['RMSE_1s']:.3f} m     @2s: {r['RMSE_2s']:.3f}   @3s: {r['RMSE_3s']:.3f}")
    print(f"   RMSE @5s  : {r['RMSE_5s']:.3f} m     @full: {r['RMSE_full']:.3f} m")
print("=" * 60)
