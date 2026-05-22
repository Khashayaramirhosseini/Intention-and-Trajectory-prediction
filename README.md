# Lane-Change Intention and Trajectory Prediction with GAT-LSTM

Multi-task models that jointly classify highway lane-change intention (right lane change vs lane keeping) and predict the ego vehicle's 2D velocity trajectory over a variable future horizon. The prediction window runs from the cutoff frame to the maneuver completion (P3) for lane-change samples and to cutoff + 5 s for lane-keeping samples, capped at 10 s globally — so each sample's prediction length depends on how long its maneuver takes, while the saved tensors share a single padded length. Trained and evaluated on the [highD](https://www.highd-dataset.com/) and [exiD](https://www.exid-dataset.com/) drone datasets.

The repository contains a preprocessing pipeline and two model variants:

- **LSTM baseline** — bidirectional LSTM encoder over the observation window.
- **GAT-LSTM** — per-frame graph attention over the four surrounding vehicles, followed by the same bidirectional LSTM stack. The graph attention layer lets the ego car (MV) attend over its neighbors (HV, TVM, PVM, PVH) and learn which one matters at each frame.

Both models share identical loss, metrics, evaluation scaffolding, and prediction-export format, enabling a controlled comparison of the graph-attention encoder against a strong recurrent baseline.

## Repository layout

```
.
├── preprocessing_pipeline.py   # Builds windowed datasets from raw CSVs
├── lstm_baseline.py            # Bidirectional-LSTM baseline trainer + evaluator
├── gat_lstm.py                 # GAT + bidirectional-LSTM trainer + evaluator
└── README.md
```

After running preprocessing, the working tree also contains:

```
processed/
├── m2/    # cutoff at P1 (maneuver onset)
│   ├── train_dataset_chunkNNN.pt
│   ├── val_dataset_chunkNNN.pt
│   ├── test_dataset_chunkNNN.pt
│   ├── test_dataset_highD_chunkNNN.pt
│   ├── test_dataset_exiD_chunkNNN.pt
│   ├── scaler_frame.pkl
│   ├── scaler_static.pkl
│   ├── scaler_target.pkl
│   └── model_config.json
└── m3/    # cutoff at P1 − 1 s (harder, predicts earlier)
    └── ...
models/<run_id>/
└── best_model_<run_id>.pt
results/<run_id>/
├── training_curves_<run_id>.png
├── confusion_matrix_<run_id>.png
├── trajectories_best_<run_id>.png
├── rmse_vs_horizon_<run_id>.png
├── error_distributions_<run_id>.png
├── training_history_<run_id>.json
└── test_metrics.json
```

## Data

The pipeline expects per-frame CSVs produced by an upstream MATLAB pipeline (not included), one per scenario class per dataset:

| File | Dataset | Class |
|------|---------|-------|
| `samples_highD_RLC.csv` | highD | Right lane change |
| `samples_highD_LK.csv` | highD | Lane keep |
| `samples_exiD_RLC_ALL.csv` | exiD | Right lane change |
| `samples_exiD_LLC_ALL.csv` | exiD | Left lane change (flipped to RLC convention) |

Each CSV holds 25 Hz tracks of the maneuvering vehicle (MV) and four surrounding vehicles in fixed semantic slots:

- **HV** — host vehicle behind the MV in the same lane
- **TVM** — target-lane vehicle in front of the MV
- **PVM** — preceding vehicle in the MV's current lane
- **PVH** — preceding vehicle in the target lane

Each event is annotated with four points of interest:

- **P0** — early lookback frame
- **P1** — maneuver onset (lateral motion begins)
- **P2** — lane crossing
- **P3** — maneuver end (settled in new lane)

The four POIs define the windowing used by preprocessing.

## Pipeline

`preprocessing_pipeline.py` performs the following passes:

1. **Load + harmonize.** Reads highD and exiD CSVs, renames exiD columns to the highD convention, downcasts to float32, renumbers `sample_id` to be globally unique.
2. **Ego-frame conversion.** Computes per-frame relative kinematics for the four surrounding vehicles (`d_lon`, `d_lat`, `dv_lon`, `dv_lat`, `da_lon`, `da_lat`) plus six MV ego features (`mv_lonVel`, `mv_latVel`, `mv_lonAcc`, `mv_latAcc`, `mv_latPos`, `mv_laneWidth`). For exiD this includes rotating world-frame positions by the MV heading; for highD it accounts for the direction-normalised velocity convention.
3. **Cross-dataset alignment.** Detects whether highD and exiD use opposite sign conventions for lateral quantities during right-lane-changes and flips exiD if needed.
4. **Lateral-offset continuity.** Repairs jumps in exiD's `mv_latLaneCenterOffset` at lane transitions, then debiases each recording so its median lateral offset is zero.
5. **Windowing.** For each event and each model config, builds an observation window right-aligned to the cutoff frame and a forward prediction window. Targets are per-step velocity, computed as `(pos[t] − pos[t-1]) × frame_rate`.
6. **Quality filtering.** Drops samples that exceed plausible kinematic bounds (lateral velocity > 4 m/s, longitudinal acceleration > 6 m/s², NaN ratio > 50%, frame-to-frame velocity jumps).
7. **Sign normalisation.** Flips left-lane-change samples so every lane-change ends with negative lateral velocity, collapsing left and right changes into a single class for training.
8. **Class balancing.** Random subsampling of the majority class to equalise RLC/LK counts.
9. **Track-grouped, scenario-stratified split.** Splits by `track` (recording), not by sample, so the same recording never appears in both train and test. 70/15/15 split, stratified by majority scenario per track and per source dataset.
10. **Streaming StandardScaler fit.** Fits per-feature `StandardScaler` over the training shards only (`partial_fit` across shards), then streams every shard a second time to apply the scalers and write per-split chunked `.pt` files.

Two model configurations are produced:

| Config | Observation cutoff | Observation length | Prediction window |
|--------|--------------------|--------------------|--------------------|
| `m2` | P1 (maneuver onset) | 75 frames (3 s) | cutoff → P3, capped at 10 s; LK samples use P2 → P2 + 5 s |
| `m3` | P1 − 1 s | 75 frames (3 s) | same as `m2` |

The observation length is fixed at 3 s. The prediction length varies per sample (it depends on how long the lane change actually takes) and is padded to a single global maximum so all samples share the same tensor shape. The padded frames are excluded from every metric via the `temporal_mask`. The exact padded length is written to `model_config.json` as `PRED_FRAMES` and is typically in the 200–250 frame range (8–10 s).

## Models

### Multi-task architecture (shared by both models)

```
            ┌─────────────────────┐
x_obs ──▶│   Encoder           │──▶ context (256-D)   ──┐
            └─────────────────────┘                       │
                                                          ├─▶ [concat] ──▶ Intention head ──▶ logits (RLC vs LK)
            ┌─────────────────────┐                       │                       │
x_static ─▶ │   Static MLP        │──▶ static_emb (32-D)──┘                       │
            └─────────────────────┘                                                │
                                                                                   ▼
                                                            class_probs = softmax(logits).detach()
                                                                                   │
                                                          context ──┬──────────────┘
                                                                    ▼
                                                 ┌─────────────────────────────────┐
                                                 │  Non-autoregressive             │
                                                 │  trajectory decoder             │
                                                 │  (LSTM + learned step embed)    │
                                                 └─────────────────────────────────┘
                                                                    │
                                                                    ▼
                                                  per-step velocity (75 × 2)
```

Key design choices:

- **Velocity prediction, not position.** The decoder emits per-step longitudinal and lateral velocity (z-scored). Velocity is bounded and roughly stationary, while position drifts. Integration to position is done at evaluation time for metric reporting.
- **Non-autoregressive decoder.** All 75 future steps are produced in one LSTM pass, with a learned per-step embedding to disambiguate timesteps. This avoids the error compounding of autoregressive rollouts.
- **Detached class probabilities into the decoder.** The decoder is conditioned on the classifier's output but the gradient is cut at that point — the classifier cannot be pushed by the trajectory loss to produce class probabilities that merely make trajectory prediction easier.
- **Multi-task loss.** `total_loss = α · cross_entropy + (1 − α) · SmoothL1`, with α tuned per model configuration. SmoothL1 (Huber) is used in place of MSE for outlier robustness.

### Baseline encoder (`lstm_baseline.py`)

A bidirectional LSTM over the 75-frame observation window. Forward and backward final hidden states are concatenated to form the 256-D context vector. Padded frames are excluded via `pack_padded_sequence`.

### GAT encoder (`gat_lstm.py`)

A per-frame graph attention layer (the `SVGraphAttention` module) runs before the LSTM:

- The MV is the query node; the four surrounding-vehicle slots provide keys and values.
- Multi-head attention (4 heads × 16-D = 64-D output) computes attention scores via scaled dot product.
- Absent neighbors are masked out before softmax (`scores = −∞` where presence == 0); a separate guard handles the all-absent case.
- The ego representation is projected and concatenated alongside the attention aggregate, with LayerNorm on each pathway.

The resulting 128-D per-frame summary is fed into the same bidirectional LSTM stack as the baseline.

Optional Weights & Biases logging (`USE_WANDB=True`) tracks per-epoch metrics, gradients, and saves the best checkpoint as a versioned artifact.

## Metrics

Reported per test set (pooled, highD-only, exiD-only):

**Classification:** accuracy, per-class precision/recall/F1, macro-F1, ROC-AUC.

**Trajectory (2D Euclidean, in metres):**
- **ADE** — Average Displacement Error at 1 s, 2 s, 3 s, 5 s, full horizon
- **FDE** — Final Displacement Error
- **RMSE** at each horizon
- Per axis (longitudinal vs lateral)
- Per class (RLC vs LK)

Per-sample predictions, targets, and errors are saved to `models/<run_id>/test_results.pt` for downstream comparison between models.

### How horizon metrics handle variable prediction lengths

Each sample's actual prediction length depends on its `pred_end` (P3 for lane changes, P2 + 5 s for lane keeping), but all samples are padded to the same global tensor length `PRED_FRAMES` for batching. The `temporal_mask` marks real frames as 1 and padded frames as 0.

A horizon metric like "RMSE @ 5 s" looks at the first `5 × FRAME_RATE = 125` frames of every sample's prediction window and averages the masked error per sample. A sample whose lane change completes in 3 s contributes only its 3 s of valid frames to that sample's per-sample mean; the padded frames are excluded. The per-sample means are then averaged across samples.

This means:

- Padded frames never contaminate any metric.
- A sample with a shorter actual horizon is *not* penalised at longer horizons; it simply contributes a per-sample average computed over its valid frames only.
- The number of samples contributing valid frames at the 5 s mark is smaller than at the 1 s mark, since not every lane change reaches 5 s. Lane-keeping samples always contribute their full 5 s.
- The "full" horizon metric averages across each sample's complete valid prediction window.

## Running

### Requirements

```
python>=3.10
torch>=2.0
numpy
pandas
scikit-learn
matplotlib
joblib
wandb           # optional, for gat_lstm.py
```

A CUDA-capable GPU is recommended but not required. Apple Silicon (MPS) is auto-detected. CPU works for small experiments.

### 1. Preprocess

Edit the paths at the top of `preprocessing_pipeline.py` (or run inside Colab — the script auto-mounts Google Drive at `/content/drive/MyDrive/GNNLstm`), then run:

```bash
python preprocessing_pipeline.py
```

Outputs land in `processed/m2/` and `processed/m3/`.

### 2. Train

Pick a model variant by setting `MODEL_ID` near the top of the trainer script:

```bash
# LSTM baseline
python lstm_baseline.py    # MODEL_ID = 'm3' by default

# GAT-LSTM
python gat_lstm.py         # DATA_MODEL_ID = 'm2', MODEL_ID = 'gat_m2'
```

Each script:

1. Loads the preprocessed split corresponding to `MODEL_ID`.
2. Trains for up to 100 epochs with early stopping (patience 15).
3. Saves the best checkpoint to `models/<run_id>/best_model_<run_id>.pt`.
4. Reloads the best checkpoint and evaluates on three test sets: pooled, highD-only, exiD-only.
5. Writes plots, metrics, and per-sample predictions to `results/<run_id>/` and `models/<run_id>/`.

### Cross-dataset ablation

Set `TRAIN_DATASET_FILTER = 'highD'` or `'exiD'` near the top of either trainer to restrict the training and validation splits to a single source dataset. Test sets remain pooled and per-dataset regardless, so cross-source generalisation can be measured.

## Reproducibility

Random seeds are fixed at 42 across Python's `random`, NumPy, and PyTorch (CPU + CUDA) in every script. The track-grouped split uses the same seed in `train_test_split`, so reruns of the pipeline produce identical splits.

## Known limitations

A few things to be aware of when interpreting results:

- **Per-dataset test sets may include borrowed samples.** When one source dataset's test split lacks a scenario class, samples of that class are borrowed from the other source's test split. This means `test_dataset_highD.pt` can contain exiD samples and vice versa. Per-dataset metrics are not strictly per-dataset.
- **GPU batch size overrides the per-model setting.** When CUDA is available, `BATCH_SIZE` is unconditionally set to 512 in both trainer scripts, overriding the per-model hyperparameter dict. Variants configured with smaller batch sizes do not actually train with those batch sizes on GPU.
- **The exiD longitudinal target uses world-frame x-displacement with `abs()`.** For road segments aligned with the world x-axis this works; for other orientations it introduces a road-frame projection error. The lateral target is correctly derived from the road-aligned `mv_latPos`.
- **Baseline vs GAT differences beyond the encoder.** The two models also differ in the static MLP (dropout in GAT, none in baseline), decoder layer count, presence of `ctx_norm` in the trajectory decoder, model selection criterion (total loss vs trajectory loss), LR scheduler patience, and use of bfloat16 mixed precision (GAT only). These are minor but should be considered when attributing performance differences to the GAT layer.
- **`PRED_SECONDS = 3` in `preprocessing_pipeline.py` is unused.** It is leftover from an earlier fixed-horizon version. The actual prediction length is determined dynamically per dataset (see "Pipeline" step 5 and the table above). Trainers read the real value from `model_config.json`.

## Conventions

- **Frame rate:** 25 Hz throughout.
- **Coordinates:** all features are expressed in the MV's road-aligned ego frame after preprocessing. Longitudinal = along the road, lateral = across the road.
- **Sign convention:** every lane-change sample is normalised to "right" (negative lateral velocity at the end of the prediction window). Left-lane-change samples are sign-flipped.
- **Classes:** `0 = RLC` (right lane change), `1 = LK` (lane keep). Left lane changes are merged into the RLC class after sign normalisation.

## Citation

If you use this code, please cite the datasets:

- Krajewski et al., *The highD Dataset: A Drone Dataset of Naturalistic Vehicle Trajectories on German Highways*, ITSC 2018.
- Moers et al., *The exiD Dataset: A Real-World Trajectory Dataset of Highly Interactive Highway Scenarios in Germany*, IV 2022.

## License

To be determined by the repository owner.
