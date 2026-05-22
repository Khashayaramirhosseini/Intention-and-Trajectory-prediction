"""
Preprocessing pipeline for the lane-change dataset.

Reads the raw highD and exiD per-frame CSVs (output of the MATLAB pipelines),
computes relative kinematics for surrounding vehicles, builds per-sample
observation/prediction windows around the lane-change points-of-interest,
applies StandardScaler to features and targets, and saves PyTorch datasets
to disk under ./processed/<model_id>/.

Two model configurations are produced:
    m2 : observation ends at P1 (maneuver onset)
    m3 : observation ends at P1 - 1 s

Each output folder contains train/val/test_dataset(_chunkNNN).pt files plus
per-feature scalers and a model_config.json describing window dimensions.
"""

import gc
import json
import os
import pickle
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


# Path / environment setup
# Colab mounts Google Drive at /content/drive; locally we read/write next
# to the notebook.

try:
    import google.colab  # type: ignore
    ON_COLAB = True
except ImportError:
    ON_COLAB = False

if ON_COLAB:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    DATA_DIR = Path('/content/drive/MyDrive/GNNLstm')
else:
    DATA_DIR = Path('/Users/khashayar/Documents/Thesis_Project/GNNLstm')

OUTPUT_DIR        = DATA_DIR / 'processed'
EXID_DATA_DIR     = DATA_DIR / 'exiD_dataset' / 'RLC_csvs'
EXID_LLC_DATA_DIR = DATA_DIR / 'exiD_dataset' / 'LLC_csvs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Environment : {'Colab + Drive' if ON_COLAB else 'local'}")
print(f"DATA_DIR    : {DATA_DIR}")
print(f"OUTPUT_DIR  : {OUTPUT_DIR}")


# Input files
RLC_FILE      = "samples_highD_RLC.csv"
LK_FILE       = "samples_highD_LK.csv"
EXID_RLC_FILE = "samples_exiD_RLC_ALL.csv"
EXID_LLC_FILE = "samples_exiD_LLC_ALL.csv"


# Window / horizon parameters
FRAME_RATE   = 25
OBS_SECONDS  = 3
PRED_SECONDS = 3
OBS_FRAMES   = OBS_SECONDS  * FRAME_RATE
PRED_FRAMES  = PRED_SECONDS * FRAME_RATE


# Prediction target.
# y_target has shape (pred_frames, 2):
#   col 0 = longitudinal velocity (m/s)
#   col 1 = lateral velocity      (m/s)
# Bounded, near-stationary distribution so AR rollouts do not drift.
TARGET_MODE = 'velocity'


# Quality filters applied AFTER windowing.
MAX_LAT_VEL   = 4.0
MAX_LON_ACC   = 6.0
MAX_NAN_RATIO = 0.5

# Per-frame velocity jump limits (catch tracker glitches, not real driving).
MAX_LON_VEL_JUMP = 5.0
MAX_LAT_VEL_JUMP = 2.0


# Fill values for absent surrounding vehicles.
FILL_LON_DIST = 200.0
FILL_LAT_DIST = 0.0
FILL_VEL      = 0.0
FILL_ACC      = 0.0


# Train/val/test split (by track).
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

SV_ROLES   = ['hv', 'tvm', 'pvm', 'pvh']
TRDEN_COLS = []


# Model configurations.
# cutoff_mode  : where the observation window ends.
#                'P2'    -> ends at lane crossing
#                'P1'    -> ends at maneuver onset
#                'P1-1s' -> ends 1 second before maneuver onset
# pred_end_mode: where the prediction window ends.
#                'P3' -> lane-change end (falls back to P2 + LK_PRED_SECONDS if P3 missing)
#                'P2' -> lane crossing
# Lane-keeping samples always use P2 as cutoff and predict to P2 + LK_PRED_SECONDS.
MODEL_CONFIGS = {
    'm2': {'cutoff_mode': 'P1',    'OBS_FRAMES': 75, 'pred_end_mode': 'P3'},
    'm3': {'cutoff_mode': 'P1-1s', 'OBS_FRAMES': 75, 'pred_end_mode': 'P3'},
}
LK_PRED_SECONDS = 5

# Cap on the prediction horizon to keep array sizes bounded.
PRED_MAX_SECONDS = 10

print(f"Target mode : {TARGET_MODE}")
print(f"Output dir  : {OUTPUT_DIR.resolve()}")
print(f"Datasets    : highD ({RLC_FILE}, {LK_FILE}) + exiD ({EXID_RLC_FILE}, {EXID_LLC_FILE})")
print(f"Models      : {list(MODEL_CONFIGS.keys())}")
for mid, cfg in MODEL_CONFIGS.items():
    print(f"  {mid}: cutoff={cfg['cutoff_mode']:6s}  obs={cfg['OBS_FRAMES']}f  pred_end={cfg['pred_end_mode']}")


# Loaders for the raw per-frame CSVs.
# Both datasets share the same downstream column convention; the loaders
# rename exiD-specific columns and force consistent dtypes.

_HD_KEEP = [
    'sample_id', 'scenario_class', 'dataset', 'track', 'MVlane',
    'lanewidth_1', 'lanewidth_2', 'global_frame', 'local_frame_idx',
    'mv_x', 'mv_y', 'mv_vx', 'mv_vy', 'mv_ax', 'mv_ay', 'mv_class',
    'hv_id', 'hv_x', 'hv_y', 'hv_vx', 'hv_vy', 'hv_ax', 'hv_ay', 'hv_flagLC',
    'tvm_id', 'tvm_x', 'tvm_y', 'tvm_vx', 'tvm_vy', 'tvm_ax', 'tvm_ay',
    'pvm_id', 'pvm_x', 'pvm_y', 'pvm_vx', 'pvm_vy', 'pvm_ax', 'pvm_ay',
    'pvh_id', 'pvh_x', 'pvh_y', 'pvh_vx', 'pvh_vy', 'pvh_ax', 'pvh_ay',
    'poi_IndexP0', 'poi_IndexP1', 'poi_IndexP2', 'poi_IndexP3',
]

_EXID_KEEP = [
    'sample_id', 'scenario', 'dataset', 'track',
    'frame', 'frame_idx', 'frameRate',
    'p0', 'p1', 'p2', 'p3',
    'mv_class', 'mv_x', 'mv_y', 'mv_heading',
    'mv_vx', 'mv_vy', 'mv_ax', 'mv_ay',
    'mv_latLaneCenterOffset', 'mv_laneWidth', 'hv_flagLC',
    'hv_id', 'hv_x', 'hv_y', 'hv_vx', 'hv_vy', 'hv_ax', 'hv_ay',
    'tvm_id', 'tvm_x', 'tvm_y', 'tvm_vx', 'tvm_vy', 'tvm_ax', 'tvm_ay',
    'pvm_id', 'pvm_x', 'pvm_y', 'pvm_vx', 'pvm_vy', 'pvm_ax', 'pvm_ay',
    'pvh_id', 'pvh_x', 'pvh_y', 'pvh_vx', 'pvh_vy', 'pvh_ax', 'pvh_ay',
]


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 to float32 and int64 to int32 to save memory."""
    for col in df.select_dtypes('float64').columns:
        df[col] = df[col].astype('float32')
    for col in df.select_dtypes('int64').columns:
        df[col] = df[col].astype('int32')
    return df


def load_csv(path: Path, scenario: str) -> pd.DataFrame:
    """Load one highD scenario CSV. `scenario` is 'RLC' or 'LK'."""
    avail = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in _HD_KEEP if c in avail]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df = _downcast(df)
    df['scenario_class'] = scenario
    for c in ['poi_IndexP0', 'poi_IndexP1', 'poi_IndexP2', 'poi_IndexP3']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32')
    df['hv_flagLC'] = pd.to_numeric(df.get('hv_flagLC', 0), errors='coerce').fillna(0).astype('int8')
    return df


def load_exid_csv(path: Path) -> pd.DataFrame:
    """Load an exiD scenario CSV and align column names with highD.

    The raw exiD sample_id restarts at 1 per recording, so we renumber it
    here using (track, sample_id) as the unique key.
    """
    avail = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in _EXID_KEEP if c in avail]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df = _downcast(df)

    df['_rec_sample'] = df['track'].astype(str) + '_' + df['sample_id'].astype(str)
    unique_keys = df['_rec_sample'].unique()
    key_to_id = {k: i + 1 for i, k in enumerate(unique_keys)}
    df['sample_id'] = df['_rec_sample'].map(key_to_id)
    df.drop(columns=['_rec_sample'], inplace=True)

    rename_map = {
        'frame_idx': 'local_frame_idx',
        'frame':     'global_frame',
        'p0':        'poi_IndexP0',
        'p1':        'poi_IndexP1',
        'p2':        'poi_IndexP2',
        'p3':        'poi_IndexP3',
    }
    df.rename(columns=rename_map, inplace=True)

    df['scenario_class'] = 'RLC'

    for c in ['poi_IndexP0', 'poi_IndexP1', 'poi_IndexP2', 'poi_IndexP3']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32')
    df['hv_flagLC'] = pd.to_numeric(df.get('hv_flagLC', 0), errors='coerce').fillna(0).astype('int8')
    df['dataset']   = 'exiD'
    return df


# Load both datasets and concatenate into a single working frame.
print("Loading highD RLC...", end=" ", flush=True)
df_rlc_hd = load_csv(DATA_DIR / RLC_FILE, 'RLC')
print(f"done ({len(df_rlc_hd):,} rows, {df_rlc_hd.memory_usage(deep=True).sum()/1e9:.2f} GB)")

print("Loading highD LK...", end=" ", flush=True)
df_lk_hd = load_csv(DATA_DIR / LK_FILE, 'LK')
print(f"done ({len(df_lk_hd):,} rows, {df_lk_hd.memory_usage(deep=True).sum()/1e9:.2f} GB)")

# Make sample_id globally unique across highD RLC + LK.
df_lk_hd['sample_id'] = df_lk_hd['sample_id'] + df_rlc_hd['sample_id'].max() + 1

df_highd = pd.concat([df_rlc_hd, df_lk_hd], ignore_index=True)
del df_rlc_hd, df_lk_hd
if 'dataset' not in df_highd.columns:
    df_highd['dataset'] = 'highD'

print("Loading exiD RLC...", end=" ", flush=True)
df_exid_rlc = load_exid_csv(EXID_DATA_DIR / EXID_RLC_FILE)
print(f"done ({len(df_exid_rlc):,} rows, {df_exid_rlc.memory_usage(deep=True).sum()/1e9:.2f} GB)")

# exiD LLC samples are merged into the LC class. The lateral sign is
# normalised later (see sign_normalize).
print("Loading exiD LLC...", end=" ", flush=True)
df_exid_llc = load_exid_csv(EXID_LLC_DATA_DIR / EXID_LLC_FILE)
print(f"done ({len(df_exid_llc):,} rows, {df_exid_llc.memory_usage(deep=True).sum()/1e9:.2f} GB)")

df_exid_llc['sample_id'] = df_exid_llc['sample_id'] + df_exid_rlc['sample_id'].max() + 1
df_exid = pd.concat([df_exid_rlc, df_exid_llc], ignore_index=True)
del df_exid_rlc, df_exid_llc

max_hd_id = df_highd['sample_id'].max()
df_exid['sample_id'] = df_exid['sample_id'] + max_hd_id

print(f"\nhighD rows  : {len(df_highd):,}  ({df_highd['sample_id'].nunique()} samples)  "
      f"{df_highd.memory_usage(deep=True).sum()/1e9:.2f} GB")
print(f"exiD  rows  : {len(df_exid):,}  ({df_exid['sample_id'].nunique()} samples)  "
      f"{df_exid.memory_usage(deep=True).sum()/1e9:.2f} GB")


# Relative kinematics for surrounding vehicles.
# The two datasets store positions and velocities in slightly different
# frames; we resolve both to a common MV-centric convention before
# concatenation.

def compute_continuous_lateral_offset(offset_values):
    """Remove the discontinuities that latLaneCenterOffset has at lane
    transitions. Whenever a frame-to-frame jump exceeds 1 m we accumulate
    a correction so the running offset stays continuous.
    """
    offset = np.asarray(offset_values, dtype=float)
    continuous = np.copy(offset)
    correction = 0.0
    for t in range(1, len(offset)):
        if np.isnan(offset[t]) or np.isnan(offset[t - 1]):
            continuous[t] = offset[t] + correction
            continue
        jump = offset[t] - offset[t - 1]
        if abs(jump) > 1.0:
            correction += -jump
        continuous[t] = offset[t] + correction
    return continuous


def compute_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-frame relative (d_lon, d_lat, dv_*, da_*) for each SV and
    the MV ego features (mv_lonVel, mv_latVel, mv_lonAcc, mv_latAcc,
    mv_latPos, mv_laneWidth). Modifies df in place.
    """
    dataset = df['dataset'].iloc[0] if 'dataset' in df.columns else 'highD'

    if dataset == 'highD' or dataset.startswith('high'):
        # highD positions and velocities are stored in a direction-normalised
        # frame already; subtract MV to get relative SV features.
        for sv in SV_ROLES:
            df[f'{sv}_d_lon']  = df[f'{sv}_x']  - df['mv_x']
            df[f'{sv}_d_lat']  = df[f'{sv}_y']  - df['mv_y']
            df[f'{sv}_dv_lon'] = df[f'{sv}_vx'] - df['mv_vx']
            df[f'{sv}_dv_lat'] = df[f'{sv}_vy'] - df['mv_vy']
            df[f'{sv}_da_lon'] = df[f'{sv}_ax'] - df['mv_ax']
            df[f'{sv}_da_lat'] = df[f'{sv}_ay'] - df['mv_ay']

        # highD mv_vx is signed by driving direction. Multiply by sign(vx)
        # so the model sees positive forward speed and signed lon accel.
        _dir = np.sign(df['mv_vx']).replace(0, 1.0)
        df['mv_lonVel'] = df['mv_vx'] * _dir
        df['mv_latVel'] = df['mv_vy']
        df['mv_lonAcc'] = df['mv_ax'] * _dir
        df['mv_latAcc'] = df['mv_ay']

        df['mv_laneWidth'] = np.where(
            df['MVlane'] == 1,
            df['lanewidth_1'],
            df['lanewidth_2'],
        )

        # In highD mv_y is measured from the lower lane boundary, so subtract
        # laneWidth/2 to express it as a lane-centre offset (matches exiD).
        df['mv_latPos'] = df['mv_y'] - df['mv_laneWidth'] / 2

    else:
        # exiD velocities/accelerations are already road-aligned.
        df['mv_lonVel'] = df['mv_vx']
        df['mv_latVel'] = df['mv_vy']
        df['mv_lonAcc'] = df['mv_ax']
        df['mv_latAcc'] = df['mv_ay']

        df['mv_latPos'] = df.groupby('sample_id', group_keys=False)['mv_latLaneCenterOffset'].transform(
            compute_continuous_lateral_offset
        )

        df['mv_laneWidth'] = pd.to_numeric(df['mv_laneWidth'], errors='coerce')

        # exiD positions are world-frame; rotate by MV heading to align
        # surrounding-vehicle deltas with the road.
        theta = np.radians(pd.to_numeric(df['mv_heading'], errors='coerce'))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        for sv in SV_ROLES:
            dx = df[f'{sv}_x'] - df['mv_x']
            dy = df[f'{sv}_y'] - df['mv_y']
            df[f'{sv}_d_lon'] =  dx * cos_t + dy * sin_t
            df[f'{sv}_d_lat'] = -dx * sin_t + dy * cos_t

            df[f'{sv}_dv_lon'] = df[f'{sv}_vx'] - df['mv_vx']
            df[f'{sv}_dv_lat'] = df[f'{sv}_vy'] - df['mv_vy']
            df[f'{sv}_da_lon'] = df[f'{sv}_ax'] - df['mv_ax']
            df[f'{sv}_da_lat'] = df[f'{sv}_ay'] - df['mv_ay']

    # Flag the lane-crossing frame.
    df['mv_laneChange'] = (df['local_frame_idx'] == df['poi_IndexP2']).astype(int)

    return df


df_highd = compute_relative_features(df_highd)
df_exid  = compute_relative_features(df_exid)


def debias_exid_latpos(df_exid: pd.DataFrame) -> pd.DataFrame:
    """Centre mv_latPos around 0 per recording.

    In any single exiD recording most frames are lane-keeping, so the
    per-recording median of mv_latPos approximates the lanelet map offset.
    Subtracting it brings every recording onto the same lateral origin.
    """
    df_exid = df_exid.copy()
    bias = df_exid.groupby('track')['mv_latPos'].transform('median')
    df_exid['mv_latPos'] -= bias

    rec_bias = df_exid.groupby('track')['mv_latPos'].median()
    print(f"  exiD mv_latPos bias correction  ({df_exid['track'].nunique()} recordings)")
    print(f"  Post-correction per-recording median: "
          f"min={rec_bias.min():+.3f}  median={rec_bias.median():+.3f}  max={rec_bias.max():+.3f} m")
    return df_exid


df_exid = debias_exid_latpos(df_exid)

df = pd.concat([df_highd, df_exid], ignore_index=True)
df['sample_uid'] = df['sample_id']

print("Relative features computed.")
print(f"  highD samples : {df_highd['sample_id'].nunique()}")
print(f"  exiD  samples : {df_exid['sample_id'].nunique()}")
print(f"  Combined rows : {len(df):,}")


# Lateral sign consistency between datasets.
# If highD and exiD encode the lane-change direction with opposite signs
# of mv_latVel, flip every lateral quantity for the dataset that doesn't
# match so that downstream sign_normalize sees a single convention.

print("=" * 60)
print("Sign convention check")
print("=" * 60)

highd_rlc = df[(df['dataset'] == 'highD') & (df['scenario_class'] == 'RLC')]
exid_rlc  = df[(df['dataset'] == 'exiD')  & (df['scenario_class'] == 'RLC')]

if not highd_rlc.empty and not exid_rlc.empty:
    hd_lc = highd_rlc[
        (highd_rlc['local_frame_idx'] >= highd_rlc['poi_IndexP1']) &
        (highd_rlc['local_frame_idx'] <= highd_rlc['poi_IndexP3'].fillna(highd_rlc['poi_IndexP2'] + 50))
    ]
    ex_lc = exid_rlc[
        (exid_rlc['local_frame_idx'] >= exid_rlc['poi_IndexP1']) &
        (exid_rlc['local_frame_idx'] <= exid_rlc['poi_IndexP3'].fillna(exid_rlc['poi_IndexP2'] + 50))
    ]
    hd_sign = np.sign(hd_lc['mv_latVel'].dropna().mean())
    ex_sign = np.sign(ex_lc['mv_latVel'].dropna().mean())

    print(f"  highD RLC mv_latVel sign: {'+' if hd_sign > 0 else '-'}")
    print(f"  exiD  RLC mv_latVel sign: {'+' if ex_sign > 0 else '-'}")
    if hd_sign == ex_sign:
        print("  Signs match. No flip needed.")
    else:
        print("  Signs differ. Flipping exiD lateral quantities.")
        exid_mask = df['dataset'] == 'exiD'
        df.loc[exid_mask, 'mv_latVel'] *= -1
        df.loc[exid_mask, 'mv_latAcc'] *= -1
        df.loc[exid_mask, 'mv_latPos'] *= -1
        for sv in SV_ROLES:
            df.loc[exid_mask, f'{sv}_d_lat']  *= -1
            df.loc[exid_mask, f'{sv}_dv_lat'] *= -1
            df.loc[exid_mask, f'{sv}_da_lat'] *= -1


# Feature column lists used by every downstream cell.
MV_EGO_COLS = [
    'mv_lonVel', 'mv_latVel', 'mv_lonAcc', 'mv_latAcc',
    'mv_latPos',
    'mv_laneWidth',
]

SV_REL_COLS = []
for sv in SV_ROLES:
    SV_REL_COLS += [
        f'{sv}_d_lon', f'{sv}_d_lat',
        f'{sv}_dv_lon', f'{sv}_dv_lat',
        f'{sv}_da_lon', f'{sv}_da_lat',
    ]

FRAME_FEATURE_COLS = MV_EGO_COLS + SV_REL_COLS  # 6 + 24 = 30
assert len(FRAME_FEATURE_COLS) == 30, f"Expected 30, got {len(FRAME_FEATURE_COLS)}"

STATIC_COLS = ['mv_class_enc', 'hv_flagLC', 'mv_laneWidth']

# Presence mask per SV: 1.0 if the surrounding vehicle was observed this frame.
for sv in SV_ROLES:
    df[f'{sv}_present'] = (
        df[f'{sv}_id'].notna() & (df[f'{sv}_id'] > 0) & df[f'{sv}_x'].notna()
    ).astype(float)

PRESENCE_COLS = [f'{sv}_present' for sv in SV_ROLES]

df['mv_class_enc'] = (df['mv_class'].str.strip().str.lower() == 'truck').astype(int)
df['scenario_enc'] = (df['scenario_class'] == 'LK').astype(int)  # RLC=0, LK=1

print(f"Frame features  : {len(FRAME_FEATURE_COLS)}  ->  {FRAME_FEATURE_COLS}")
print(f"Presence masks  : {PRESENCE_COLS}")
print(f"Static features : {len(STATIC_COLS)}  ->  {STATIC_COLS}")


# Windowing.
# For one sample (one event in the dataset), resolve cutoff and prediction
# end, then build right-aligned observation and forward prediction arrays.

def resolve_poi(grp, fi, fi_set, fi_to_idx, gf_vals, global_to_local, col):
    """Map a stored POI index back to a local_frame_idx slot, handling the
    fact that some recordings store POI values as global frame numbers."""
    raw = grp[col].iloc[0]
    if pd.isna(raw):
        return None
    raw = int(raw)
    if raw in fi_set:
        return raw
    if raw in global_to_local:
        return global_to_local[raw]
    if raw == int(gf_vals[-1]) + 1:
        return int(fi[-1])
    return None


def window_sample(
    grp: pd.DataFrame,
    obs_frames: int,
    pred_frames: int,
    frame_feature_cols: list,
    presence_cols: list,
    static_cols: list,
    target_mode: str,
    cutoff_mode: str = 'P1',
    pred_end_mode: str = 'P3',
    lk_pred_seconds: int = 5,
    frame_rate: int = 25,
    offset_frames: int = 0,
):
    """Build a single windowed sample from a per-event DataFrame.

    The observation window is right-aligned to `cutoff`. The prediction
    window starts at `cutoff` and ends at the resolved prediction end
    (P2 / P3 / P2 + lk_pred_seconds depending on mode and POI availability).
    Returns None if the sample doesn't have enough valid frames.

    Target y_target has shape (pred_frames, 2):
      col 0 = longitudinal velocity (m/s)
      col 1 = lateral velocity      (m/s)
    Computed as (pos[t] - pos[t-1]) * frame_rate.
    """
    grp = grp.sort_values('local_frame_idx').reset_index(drop=True)

    fi        = grp['local_frame_idx'].values.astype(int)
    fi_set    = set(fi)
    fi_to_idx = {f: i for i, f in enumerate(fi)}
    gf_vals   = grp['global_frame'].values.astype(int)
    global_to_local = dict(zip(gf_vals, fi))

    scenario = grp['scenario_class'].iloc[0]

    p2 = resolve_poi(grp, fi, fi_set, fi_to_idx, gf_vals, global_to_local, 'poi_IndexP2')
    if p2 is None:
        return None

    if scenario == 'LK':
        cutoff   = p2
        pred_end = p2 + lk_pred_seconds * frame_rate
        if offset_frames > 0:
            cutoff = cutoff - offset_frames
            if cutoff < int(fi[0]):
                return None
    else:
        if cutoff_mode == 'P2':
            cutoff = p2
        elif cutoff_mode in ('P1', 'P1-1s'):
            p1 = resolve_poi(grp, fi, fi_set, fi_to_idx, gf_vals, global_to_local, 'poi_IndexP1')
            if p1 is None:
                return None
            cutoff = p1 if cutoff_mode == 'P1' else max(int(fi[0]), p1 - frame_rate)
        else:
            return None
        if offset_frames > 0:
            cutoff = cutoff - offset_frames
            if cutoff < int(fi[0]):
                return None

        if pred_end_mode == 'P2':
            pred_end = p2
        else:
            p3 = resolve_poi(grp, fi, fi_set, fi_to_idx, gf_vals, global_to_local, 'poi_IndexP3')
            pred_end = p3 if p3 is not None else p2 + lk_pred_seconds * frame_rate

    pred_end = min(pred_end, int(fi[-1]))
    if pred_end <= cutoff:
        return None

    all_feature_data  = grp[frame_feature_cols].values.astype(float)
    all_presence_data = grp[presence_cols].values.astype(float)
    mv_latpos_vals    = grp['mv_latPos'].values.astype(float)
    mv_x_vals         = grp['mv_x'].values.astype(float)

    mv_valid_mask = grp['mv_x'].notna().values
    mv_valid_fi   = fi[mv_valid_mask]
    mv_before_cut = mv_valid_fi[mv_valid_fi <= cutoff]

    # Observation window, right-aligned to cutoff.
    x_obs              = np.full((obs_frames, len(frame_feature_cols)), np.nan)
    sv_mask_obs        = np.zeros((obs_frames, len(presence_cols)))
    temporal_mask_obs  = np.zeros(obs_frames)

    if len(mv_before_cut) > 0:
        valid_obs_fi = mv_before_cut[-obs_frames:]
        n_valid      = len(valid_obs_fi)
        for k, frame in enumerate(valid_obs_fi):
            tgt = obs_frames - n_valid + k
            if frame in fi_to_idx:
                row = fi_to_idx[frame]
                x_obs[tgt]            = all_feature_data[row]
                sv_mask_obs[tgt]      = all_presence_data[row]
                temporal_mask_obs[tgt] = 1.0

    if temporal_mask_obs.sum() < obs_frames * 0.25:
        return None

    # Prediction window, capped at pred_frames.
    x_pred             = np.full((pred_frames, len(frame_feature_cols)), np.nan)
    sv_mask_pred       = np.zeros((pred_frames, len(presence_cols)))
    temporal_mask_pred = np.zeros(pred_frames)

    for k in range(pred_frames):
        frame = cutoff + k
        if frame > pred_end:
            break
        if frame in fi_to_idx:
            row = fi_to_idx[frame]
            if mv_valid_mask[row]:
                x_pred[k]             = all_feature_data[row]
                sv_mask_pred[k]       = all_presence_data[row]
                temporal_mask_pred[k] = 1.0

    sv_mask       = np.concatenate([sv_mask_obs, sv_mask_pred], axis=0)
    temporal_mask = np.concatenate([temporal_mask_obs, temporal_mask_pred], axis=0)

    # y_target: per-step velocity, NaN where either endpoint is missing.
    y_raw = np.full((pred_frames, 2), np.nan)
    for k in range(pred_frames):
        frame      = cutoff + k
        frame_prev = cutoff + k - 1
        if frame > pred_end:
            break
        if frame in fi_to_idx and frame_prev in fi_to_idx:
            row      = fi_to_idx[frame]
            row_prev = fi_to_idx[frame_prev]
            if not (np.isnan(mv_x_vals[row])      or np.isnan(mv_x_vals[row_prev]) or
                    np.isnan(mv_latpos_vals[row]) or np.isnan(mv_latpos_vals[row_prev])):
                y_raw[k, 0] = abs((mv_x_vals[row]      - mv_x_vals[row_prev])      * frame_rate)
                y_raw[k, 1] =    (mv_latpos_vals[row] - mv_latpos_vals[row_prev]) * frame_rate

    x_static = grp[static_cols].iloc[0].values.astype(float)

    return {
        'x_obs':             x_obs,
        'x_pred':            x_pred,
        'sv_mask':           sv_mask,
        'temporal_mask':     temporal_mask,
        'y_target':          y_raw,
        'x_static':          x_static,
        'label':             int(grp['scenario_enc'].iloc[0]),
        'sample_id':         int(grp['sample_id'].iloc[0]),
        'cutoff_frame':      cutoff,
        'pred_end_frame':    pred_end,
        'scenario':          scenario,
        't_to_cutoff_frames': offset_frames,
    }


# Helpers shared across all models for the streaming preprocessing loop.
idx_latVel = FRAME_FEATURE_COLS.index('mv_latVel')
idx_lonAcc = FRAME_FEATURE_COLS.index('mv_lonAcc')
N_MV_EGO   = len(MV_EGO_COLS)


def nan_ratio_obs(s):
    return float(np.isnan(s['x_obs'][:, :N_MV_EGO]).all(axis=1).mean())


def max_abs_feature(s, col_idx):
    combined = np.concatenate([s['x_obs'][:, col_idx], s['x_pred'][:, col_idx]])
    valid    = combined[~np.isnan(combined)]
    return float(np.max(np.abs(valid))) if len(valid) > 0 else 0.0


def filter_samples(samples_raw, verbose=True):
    """Apply latVel / lonAcc / NaN-ratio / velocity-jump filters."""
    s1 = [s for s in samples_raw if max_abs_feature(s, idx_latVel) <= MAX_LAT_VEL]
    s2 = [s for s in s1          if max_abs_feature(s, idx_lonAcc) <= MAX_LON_ACC]
    s3 = [s for s in s2          if nan_ratio_obs(s) <= MAX_NAN_RATIO]
    s4 = []
    for s in s3:
        y = np.asarray(s['y_target'])
        if np.all(np.isnan(y)):
            continue
        valid_rows = ~np.isnan(y).any(axis=1)
        if valid_rows.sum() < 2:
            s4.append(s)
            continue
        y_valid = y[valid_rows]
        diffs   = np.abs(np.diff(y_valid, axis=0))
        max_jump_lon = diffs[:, 0].max() if len(diffs) > 0 else 0
        max_jump_lat = diffs[:, 1].max() if len(diffs) > 0 else 0
        if max_jump_lon > MAX_LON_VEL_JUMP or max_jump_lat > MAX_LAT_VEL_JUMP:
            continue
        s4.append(s)
    if verbose:
        print(f"    Filter: {len(samples_raw)} -> latVel:{len(s1)} -> lonAcc:{len(s2)} "
              f"-> nan:{len(s3)} -> jumps:{len(s4)}")
    return s4


def fill_nans(s):
    """Interpolate MV ego NaNs in-place, fill SV NaNs with sentinel constants."""
    FILL_MAP = {}
    for sv in SV_ROLES:
        FILL_MAP[f'{sv}_d_lon'] = FILL_LON_DIST
        FILL_MAP[f'{sv}_d_lat'] = FILL_LAT_DIST
        for f in ['dv_lon', 'dv_lat', 'da_lon', 'da_lat']:
            FILL_MAP[f'{sv}_{f}'] = 0.0
    for key in ('x_obs', 'x_pred'):
        arr = s[key].copy()
        for c in range(N_MV_EGO):
            col  = arr[:, c]
            nans = np.isnan(col)
            if nans.any() and not nans.all():
                xs = np.where(~nans)[0]
                arr[nans, c] = np.interp(np.where(nans)[0], xs, col[xs])
            elif nans.all():
                arr[:, c] = 0.0
        for ci, col_name in enumerate(FRAME_FEATURE_COLS[N_MV_EGO:], start=N_MV_EGO):
            fill_val = FILL_MAP.get(col_name, 0.0)
            arr[np.isnan(arr[:, ci]), ci] = fill_val
        s[key] = arr
    s['x_static'] = np.nan_to_num(s['x_static'], nan=0.0)
    return s


class LaneChangeDataset(Dataset):
    """Wraps a list of windowed samples as a torch Dataset."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        def t(k, dt):
            arr = np.array(s[k], dtype=np.float32 if dt == torch.float32 else np.int64)
            return torch.tensor(arr, dtype=dt)
        out = {
            'x_obs':         t('x_obs',         torch.float32),
            'x_static':      t('x_static',      torch.float32),
            'temporal_mask': t('temporal_mask',  torch.float32),
            'sv_mask':       t('sv_mask',        torch.float32),
            'y_target':      t('y_target',       torch.float32),
            'label':         t('label',          torch.long),
            'sample_id':     t('sample_id',      torch.long),
        }
        if 't_to_cutoff_frames' in s:
            out['t_to_cutoff_frames'] = torch.tensor(int(s['t_to_cutoff_frames']), dtype=torch.long)
        return out


# Indices of all lateral columns (used to flip sign for LLC samples so the
# whole LC class shares one direction).
LAT_COLS = (
    ['mv_latVel', 'mv_latAcc', 'mv_latPos']
    + [f'{sv}_d_lat'  for sv in SV_ROLES]
    + [f'{sv}_dv_lat' for sv in SV_ROLES]
    + [f'{sv}_da_lat' for sv in SV_ROLES]
)
LAT_IDXS = [FRAME_FEATURE_COLS.index(c) for c in LAT_COLS if c in FRAME_FEATURE_COLS]


def sign_normalize(samples):
    """Flip lateral quantities so every RLC sample ends with negative lat
    velocity. Returns the modified list plus the count of flipped samples.
    """
    n_flipped = 0
    out = []
    for s in samples:
        if s['scenario'] != 'RLC':
            out.append(s)
            continue
        y = np.asarray(s['y_target'])
        valid_lat = y[:, 1][~np.isnan(y[:, 1])]
        if len(valid_lat) == 0 or valid_lat[-1] <= 0:
            out.append(s)
            continue
        s = dict(s)
        for key in ('x_obs', 'x_pred'):
            arr = s[key].copy()
            arr[:, LAT_IDXS] *= -1
            s[key] = arr
        y_copy = np.asarray(s['y_target']).copy()
        y_copy[:, 1] *= -1
        s['y_target'] = y_copy.tolist() if isinstance(s['y_target'], list) else y_copy
        n_flipped += 1
        out.append(s)
    return out, n_flipped


def _process_event(sid, grp, _offsets, _obs_frames, _pred_frames,
                   _frame_cols, _pres_cols, _static_cols, _target_mode,
                   _cutoff_mode, _pred_end_mode, _lk_pred_seconds, _frame_rate):
    """Worker for joblib. Returns (list of samples, skipped counts per offset)."""
    out = []
    skipped = {off: 0 for off in _offsets}
    ds_tag  = grp['dataset'].iloc[0]
    trk_tag = f"{ds_tag}::{grp['track'].iloc[0]}"
    for off in _offsets:
        r = window_sample(
            grp, _obs_frames, _pred_frames,
            _frame_cols, _pres_cols, _static_cols, _target_mode,
            cutoff_mode=_cutoff_mode, pred_end_mode=_pred_end_mode,
            lk_pred_seconds=_lk_pred_seconds, frame_rate=_frame_rate,
            offset_frames=off,
        )
        if r is None:
            skipped[off] += 1
            continue
        r['dataset'] = ds_tag
        r['track']   = trk_tag
        out.append(r)
    return out, skipped


# Main per-model preprocessing loop.
# For every model config we:
#   1. discover the maximum prediction horizon in the data,
#   2. window every event in parallel and stream results to disk in shards,
#   3. balance the RLC/LK class counts via random subsampling,
#   4. split tracks into train / val / test (stratified per dataset),
#   5. fit StandardScalers on the training shards (partial_fit),
#   6. stream all shards again, apply the scalers, and write final chunked
#      .pt files into ./processed/<mid>/.

SHARD_SIZE = 5000
SAVE_CHUNK = 15000

grouped = df.groupby('sample_id')

for mid, cfg in MODEL_CONFIGS.items():
    cutoff_mode   = cfg['cutoff_mode']
    pred_end_mode = cfg.get('pred_end_mode', 'P3')
    obs_frames    = cfg['OBS_FRAMES']
    out_dir       = OUTPUT_DIR / mid
    shard_dir     = out_dir / '_pass2_shards'
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" Model {mid.upper()}  cutoff={cutoff_mode}  pred_end={pred_end_mode}  obs={obs_frames}f")
    print(f"{'='*60}")

    # Pass 1: discover the maximum prediction horizon across all events.
    print(f"  Pass 1: computing max prediction horizon (pred_end={pred_end_mode})...")
    max_pred = 0
    for sid, grp in grouped:
        grp     = grp.sort_values('local_frame_idx').reset_index(drop=True)
        fi      = grp['local_frame_idx'].values.astype(int)
        fi_set  = set(fi)
        gf_vals = grp['global_frame'].values.astype(int)
        global_to_local = dict(zip(gf_vals, fi))
        scenario = grp['scenario_class'].iloc[0]

        p2_raw = grp['poi_IndexP2'].iloc[0]
        if pd.isna(p2_raw):
            continue
        p2_raw = int(p2_raw)
        if p2_raw in fi_set:
            p2 = p2_raw
        elif p2_raw in global_to_local:
            p2 = global_to_local[p2_raw]
        elif p2_raw == int(gf_vals[-1]) + 1:
            p2 = int(fi[-1])
        else:
            continue

        if scenario == 'LK':
            pred_len = LK_PRED_SECONDS * FRAME_RATE
        else:
            if cutoff_mode == 'P2':
                cutoff = p2
            elif cutoff_mode in ('P1', 'P1-1s'):
                p1_raw = grp['poi_IndexP1'].iloc[0]
                if pd.isna(p1_raw):
                    continue
                p1_raw = int(p1_raw)
                if p1_raw in fi_set:
                    p1 = p1_raw
                elif p1_raw in global_to_local:
                    p1 = global_to_local[p1_raw]
                else:
                    continue
                cutoff = p1 if cutoff_mode == 'P1' else max(int(fi[0]), p1 - FRAME_RATE)
            else:
                continue

            if pred_end_mode == 'P2':
                raw_end = p2
            else:
                p3_raw = grp['poi_IndexP3'].iloc[0]
                if not pd.isna(p3_raw):
                    p3_raw = int(p3_raw)
                    if p3_raw in fi_set:
                        raw_end = p3_raw
                    elif p3_raw in global_to_local:
                        raw_end = global_to_local[p3_raw]
                    else:
                        raw_end = p2 + LK_PRED_SECONDS * FRAME_RATE
                else:
                    raw_end = p2 + LK_PRED_SECONDS * FRAME_RATE
            pred_end = min(raw_end, int(fi[-1]))
            pred_len = max(0, pred_end - cutoff)

        max_pred = max(max_pred, pred_len)

    pred_frames_raw = max_pred
    pred_frames     = min(max_pred, PRED_MAX_SECONDS * FRAME_RATE)
    if pred_frames_raw > pred_frames:
        print(f"  Max pred horizon : {pred_frames_raw} frames ({pred_frames_raw/FRAME_RATE:.1f}s) "
              f"capped at {pred_frames} ({pred_frames/FRAME_RATE:.1f}s)")
    else:
        print(f"  Max pred horizon : {pred_frames} frames ({pred_frames/FRAME_RATE:.1f}s)")

    # Pass 2: window every event in parallel, flushing to shard files on disk.
    if cfg.get('SLIDING', False):
        offsets = list(range(0, cfg['SLIDE_MAX_FRAMES'] + 1, cfg['SLIDE_STRIDE']))
        print(f"  Sliding mode  : offsets={offsets} frames  ({len(offsets)} per event)")
    else:
        offsets = [0]

    shard_buf            = []
    shard_idx            = 0
    all_index            = []
    skipped_by_offset    = {off: 0 for off in offsets}
    ds_counts            = {}
    n_total_filtered_out = 0
    n_total_flipped      = 0

    def _flush_shard():
        nonlocal shard_idx, n_total_filtered_out, n_total_flipped
        if not shard_buf:
            return
        buf, n_flipped = sign_normalize(shard_buf)
        n_total_flipped += n_flipped
        n_before = len(buf)
        buf = filter_samples(buf, verbose=False)
        n_total_filtered_out += (n_before - len(buf))
        buf = [fill_nans(s) for s in buf]

        for j, s in enumerate(buf):
            all_index.append({
                'shard':              shard_idx,
                'pos':                j,
                'label':              int(s['label']),
                'dataset':            s['dataset'],
                'track':              s['track'],
                'scenario':           s['scenario'],
                'sample_id':          int(s['sample_id']),
                't_to_cutoff_frames': int(s.get('t_to_cutoff_frames', 0)),
            })
        with open(shard_dir / f'shard_{shard_idx:04d}.pkl', 'wb') as f:
            pickle.dump(buf, f, protocol=pickle.HIGHEST_PROTOCOL)
        shard_idx += 1
        shard_buf.clear()

    print(f"  Streaming Pass 2 (parallel windowing + on-the-fly shard write)...", flush=True)
    _t = time.time()
    N_WORKERS = max(1, (os.cpu_count() or 4) - 1)

    gen = Parallel(n_jobs=N_WORKERS, backend='loky', batch_size=64,
                   return_as='generator', verbose=2)(
        delayed(_process_event)(
            sid, grp, offsets, obs_frames, pred_frames,
            FRAME_FEATURE_COLS, PRESENCE_COLS, STATIC_COLS, TARGET_MODE,
            cutoff_mode, pred_end_mode,
            LK_PRED_SECONDS, FRAME_RATE,
        ) for sid, grp in grouped
    )
    for samples_for_event, skipped_per_offset in gen:
        shard_buf.extend(samples_for_event)
        for r in samples_for_event:
            ds_counts[r['dataset']] = ds_counts.get(r['dataset'], 0) + 1
        for off, n in skipped_per_offset.items():
            skipped_by_offset[off] += n
        if len(shard_buf) >= SHARD_SIZE:
            _flush_shard()
    _flush_shard()
    del gen

    # Release joblib worker memory before the next pass.
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True)
    except Exception:
        pass
    gc.collect()

    print(f"  Pass 2 complete in {time.time()-_t:.1f}s  "
          f"({len(all_index)} kept, {n_total_filtered_out} filtered out, "
          f"{n_total_flipped} sign-flipped, {shard_idx} shards on disk)", flush=True)
    if cfg.get('SLIDING', False):
        print(f"  Skipped per offset: { {f'{o/FRAME_RATE:.1f}s': n for o, n in skipped_by_offset.items()} }")

    if len(all_index) == 0:
        print(f"  [warn] No samples after windowing for {mid}.")
        shutil.rmtree(shard_dir, ignore_errors=True)
        continue

    # Balance RLC vs LK counts via random subsampling at the index level.
    rlc_idx = np.array([i for i, e in enumerate(all_index) if e['scenario'] == 'RLC'])
    lk_idx  = np.array([i for i, e in enumerate(all_index) if e['scenario'] == 'LK'])
    rng_bal = np.random.default_rng(RANDOM_SEED)
    n_keep  = min(len(rlc_idx), len(lk_idx))
    if len(lk_idx)  > n_keep:
        lk_idx  = rng_bal.choice(lk_idx,  size=n_keep, replace=False)
    if len(rlc_idx) > n_keep:
        rlc_idx = rng_bal.choice(rlc_idx, size=n_keep, replace=False)
    bal_positions = np.concatenate([rlc_idx, lk_idx])
    bal_index     = [all_index[i] for i in bal_positions]
    print(f"  Balanced: RLC={len(rlc_idx)} LK={len(lk_idx)}  total={len(bal_index)}")

    # Track-grouped, scenario-stratified split, per dataset.
    train_pos       = []
    val_pos         = []
    test_pos_by_ds  = {}
    for ds_tag in sorted(set(e['dataset'] for e in bal_index)):
        ds_entries = [(i, e) for i, e in enumerate(bal_index) if e['dataset'] == ds_tag]
        trk_to_positions = defaultdict(list)
        for i, e in ds_entries:
            trk_to_positions[e['track']].append(i)
        ds_tracks = list(trk_to_positions)

        def majority(t, _bal=bal_index, _map=trk_to_positions):
            scns = [_bal[i]['scenario'] for i in _map[t]]
            return max(set(scns), key=scns.count)
        trk_scn = np.array([majority(t) for t in ds_tracks])

        n_rlc_t = int((trk_scn == 'RLC').sum())
        n_lk_t  = int((trk_scn == 'LK').sum())
        can_stratify = min(n_rlc_t, n_lk_t) >= 2
        strat1 = trk_scn if can_stratify else None
        if not can_stratify:
            print(f"  [{ds_tag}] single-class (RLC tracks={n_rlc_t}, LK tracks={n_lk_t}) - skipping stratification")

        tr_trk, temp_trk = train_test_split(np.array(ds_tracks), test_size=1 - TRAIN_RATIO,
                                            stratify=strat1, random_state=RANDOM_SEED)
        temp_scn_trk = np.array([majority(t) for t in temp_trk])
        n_rlc_temp   = int((temp_scn_trk == 'RLC').sum())
        n_lk_temp    = int((temp_scn_trk == 'LK').sum())
        can_stratify2 = can_stratify and min(n_rlc_temp, n_lk_temp) >= 2
        strat2 = temp_scn_trk if can_stratify2 else None
        if can_stratify and not can_stratify2:
            print(f"  [{ds_tag}] temp split has too few of one class (RLC={n_rlc_temp}, LK={n_lk_temp}) - unstratified fallback")
        vl_trk, te_trk = train_test_split(temp_trk, test_size=0.5,
                                          stratify=strat2, random_state=RANDOM_SEED)

        tr_set = set(tr_trk)
        vl_set = set(vl_trk)
        te_set = set(te_trk)
        ds_tr = [i for i, e in ds_entries if e['track'] in tr_set]
        ds_vl = [i for i, e in ds_entries if e['track'] in vl_set]
        ds_te = [i for i, e in ds_entries if e['track'] in te_set]
        train_pos.extend(ds_tr)
        val_pos.extend(ds_vl)
        test_pos_by_ds[ds_tag] = ds_te
        print(f"  Split[{ds_tag}]: tracks tr/vl/te = {len(tr_trk)}/{len(vl_trk)}/{len(te_trk)}  "
              f"samples = {len(ds_tr)}/{len(ds_vl)}/{len(ds_te)}")

    # When one dataset's test set lacks a scenario class, borrow some
    # samples of that class from another dataset's test set so the pooled
    # test set always covers both classes per recording source.
    scen_arr = np.array([e['scenario'] for e in bal_index])
    for ds_tag, te_list in list(test_pos_by_ds.items()):
        present = set(scen_arr[te_list])
        missing = {'RLC', 'LK'} - present
        for cls in missing:
            donor_idx = []
            for d, d_te in test_pos_by_ds.items():
                if d == ds_tag:
                    continue
                donor_idx.extend([i for i in d_te if scen_arr[i] == cls])
            if donor_idx:
                print(f"  [{ds_tag}] borrowing {len(donor_idx)} {cls} test samples")
                test_pos_by_ds[ds_tag] = list(set(test_pos_by_ds[ds_tag] + donor_idx))

    test_pos = sorted(set().union(*[set(v) for v in test_pos_by_ds.values()]))
    print(f"  Split[TOTAL]: train={len(train_pos)} val={len(val_pos)} test={len(test_pos)}")

    # Fit StandardScalers by streaming the training shards (partial_fit).
    print(f"  Fitting scalers via streaming...", flush=True)
    _t = time.time()
    scaler_frame  = StandardScaler()
    scaler_static = StandardScaler()
    scaler_target = StandardScaler()
    STATIC_CONT_IDX = [i for i, c in enumerate(STATIC_COLS) if c not in ('mv_class_enc', 'hv_flagLC')]

    train_by_shard = defaultdict(list)
    for pos in train_pos:
        e = bal_index[pos]
        train_by_shard[e['shard']].append(e['pos'])

    for shard_id in sorted(train_by_shard):
        with open(shard_dir / f'shard_{shard_id:04d}.pkl', 'rb') as f:
            shard_data = pickle.load(f)
        x_obs_chunks    = []
        x_static_chunks = []
        y_chunks        = []
        for sample_pos in train_by_shard[shard_id]:
            s = shard_data[sample_pos]
            x_obs_chunks.append(s['x_obs'].reshape(-1, s['x_obs'].shape[-1]))
            x_static_chunks.append(s['x_static'])
            y = np.asarray(s['y_target'])
            valid = y[~np.isnan(y).any(axis=1)]
            if len(valid):
                y_chunks.append(valid)
        if x_obs_chunks:
            scaler_frame.partial_fit(np.concatenate(x_obs_chunks, axis=0))
        if x_static_chunks:
            X_st = np.array([x[STATIC_CONT_IDX] for x in x_static_chunks])
            scaler_static.partial_fit(X_st)
        if y_chunks:
            scaler_target.partial_fit(np.concatenate(y_chunks, axis=0))
        del shard_data, x_obs_chunks, x_static_chunks, y_chunks
        gc.collect()

    print(f"  Scaler fit: {time.time()-_t:.1f}s")
    print(f"  Target scaler : mean={scaler_target.mean_}  scale={scaler_target.scale_}")

    # Stream all shards a second time, apply the scalers, distribute samples
    # to split buffers, flush to disk in chunks.
    print(f"  Applying scalers + saving per-split chunks (streaming)...", flush=True)
    _t = time.time()

    train_set = set(train_pos)
    val_set   = set(val_pos)
    test_set  = set(test_pos)
    test_ds_sets = {ds: set(v) for ds, v in test_pos_by_ds.items()}

    shard_to_positions = defaultdict(list)
    for bal_pos, entry in enumerate(bal_index):
        shard_to_positions[entry['shard']].append((bal_pos, entry['pos']))

    split_buffers          = {'train': [], 'val': [], 'test': []}
    split_chunks_written   = {'train': 0,  'val': 0,  'test': 0}
    test_ds_buffers        = {ds: [] for ds in test_ds_sets}
    test_ds_chunks_written = {ds: 0 for ds in test_ds_sets}

    def _flush_split(split_name, force=False):
        buf = split_buffers[split_name]
        if not buf or (len(buf) < SAVE_CHUNK and not force):
            return
        idx = split_chunks_written[split_name]
        torch.save(LaneChangeDataset(buf[:]),
                   out_dir / f'{split_name}_dataset_chunk{idx:03d}.pt')
        split_chunks_written[split_name] += 1
        buf.clear()

    def _flush_test_ds(ds_tag, force=False):
        buf = test_ds_buffers[ds_tag]
        if not buf or (len(buf) < SAVE_CHUNK and not force):
            return
        idx = test_ds_chunks_written[ds_tag]
        torch.save(LaneChangeDataset(buf[:]),
                   out_dir / f'test_dataset_{ds_tag}_chunk{idx:03d}.pt')
        test_ds_chunks_written[ds_tag] += 1
        buf.clear()

    n_features = len(FRAME_FEATURE_COLS)
    for shard_id in sorted(shard_to_positions):
        with open(shard_dir / f'shard_{shard_id:04d}.pkl', 'rb') as f:
            shard_data = pickle.load(f)
        for s in shard_data:
            s['x_obs']  = scaler_frame.transform(s['x_obs'])
            s['x_pred'] = scaler_frame.transform(s['x_pred'])
            xs = s['x_static'].copy()
            xs[STATIC_CONT_IDX] = scaler_static.transform(xs[STATIC_CONT_IDX].reshape(1, -1)).flatten()
            s['x_static'] = xs
            y = np.asarray(s['y_target']).copy()
            valid = ~np.isnan(y).any(axis=1)
            if valid.any():
                y[valid] = scaler_target.transform(y[valid])
            s['y_target'] = y
        for bal_pos, sample_pos in shard_to_positions[shard_id]:
            s = shard_data[sample_pos]
            if bal_pos in train_set: split_buffers['train'].append(s)
            if bal_pos in val_set:   split_buffers['val'].append(s)
            if bal_pos in test_set:  split_buffers['test'].append(s)
            for ds_tag, ds_set in test_ds_sets.items():
                if bal_pos in ds_set:
                    test_ds_buffers[ds_tag].append(s)
        for split_name in ('train', 'val', 'test'):
            _flush_split(split_name)
        for ds_tag in test_ds_sets:
            _flush_test_ds(ds_tag)
        del shard_data
        gc.collect()

    for split_name in ('train', 'val', 'test'):
        _flush_split(split_name, force=True)
    for ds_tag in test_ds_sets:
        _flush_test_ds(ds_tag, force=True)

    print(f"  Saved chunks: train={split_chunks_written['train']}  "
          f"val={split_chunks_written['val']}  test={split_chunks_written['test']}  "
          f"per-ds test={ {k: v for k, v in test_ds_chunks_written.items()} }  "
          f"in {time.time()-_t:.1f}s")

    # Save scalers and the model_config.json that the trainers read.
    with open(out_dir / 'scaler_frame.pkl', 'wb') as f:
        pickle.dump({'scaler': scaler_frame,
                     'cols_to_scale': list(range(n_features)),
                     'feature_names': FRAME_FEATURE_COLS}, f)
    with open(out_dir / 'scaler_static.pkl', 'wb') as f:
        pickle.dump({'scaler': scaler_static,
                     'cols_to_scale': STATIC_CONT_IDX,
                     'feature_names': STATIC_COLS}, f)
    with open(out_dir / 'scaler_target.pkl', 'wb') as f:
        pickle.dump({'scaler': scaler_target,
                     'feature_names': ['vel_lon_mps', 'vel_lat_mps']}, f)

    with open(out_dir / 'model_config.json', 'w') as f:
        json.dump({**cfg,
                   'PRED_FRAMES': pred_frames,
                   'n_features':  n_features,
                   'n_static':    len(STATIC_COLS),
                   'target_mode': TARGET_MODE}, f, indent=2)

    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"  Cleaned shards. Saved to {out_dir}/")

    del all_index, bal_index, train_pos, val_pos, test_pos, test_pos_by_ds
    del split_buffers, test_ds_buffers, shard_to_positions, train_by_shard, scen_arr
    gc.collect()

print("\nAll models preprocessed.")
