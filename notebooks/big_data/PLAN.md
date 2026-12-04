# Project T.H.A.N.O.S. — Full-Dataset (`big_data`) Architecture & Execution Plan

> **Branch:** `big_data` · **Directory:** `notebooks/big_data/` (symmetric to Wilbert's mini investigation ladder in `notebooks/experiments/`)
> **Hypothesis (H1):** Constraining both the input (sEMG muscle synergies / predictive subspace) and the output (kinematic eigenpostures / predictive pose basis) of a temporal hand-pose decoder with biologically grounded, low-dimensional structure shared across users improves cross-user generalization and reduces target-user calibration data requirements.

---

## 1. Complete Anatomy of the `emg2pose` Full Dataset

Verified directly from `emg2pose_metadata.csv` (5.67 MB) and Meta's S3 archive (`emg2pose_dataset.tar`):

### 1.1 Scale & Storage Format
- **Total archive size:** `462,824,048,640` bytes (**431.04 GiB**) at `https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar`.
- **Archive format:** Uncompressed POSIX USTAR `.tar` (`Content-Type: application/x-tar`) with `Accept-Ranges: bytes`. Individual `.hdf5` URLs return HTTP 403 Forbidden, so access goes through the `.tar` endpoint.
- **Member paths:** `emg2pose_data/<filename>.hdf5` (83–93 characters; all fit in standard 512-byte USTAR headers).
- **Pretrained checkpoints:** `https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_model_checkpoints.tar.gz` (248 MB: `tracking_vemg2pose.ckpt`, `regression_vemg2pose.ckpt`, `regression_neuropose.ckpt`).
- **Recordings & subjects:** **25,253** HDF5 files across **193 participants**, **751 sessions**, and **29 stages** (**424.18 total recording-hours** across left and right wrists; mean 60.47 s/recording, range 0.92–373.78 s).

### 1.2 HDF5 File Schema (`emg2pose.data.Emg2PoseSessionData`)
Each `.hdf5` file (~17–21 MB) contains one group `emg2pose`:
- `emg2pose/timeseries`: compound dataset with fields:
  - `emg`: `(T, 16)` float, 2,000 Hz surface EMG from a 16-channel wristband (already hardware high-pass filtered).
  - `joint_angles`: `(T, 20)` float, 20 hand joint angles in **radians** (converted to degrees in `prep.py`). Tracking failures / IK failures are encoded as rows where all 20 angles are `0.0` (or `NaN`).
  - `time`: `(T,)` float64 Unix timestamps (~0.0005 s step).
- `emg2pose.attrs`: `session`, `user`, `stage`, `side` (`left`/`right`), `moving_hand` (`both`/`left`/`right`), `start`, `end`, `num_channels`, `dataset`, `sample_rate`, `held_out_stage`, etc.

### 1.3 Official Meta Benchmark Splits (`split` × `generalization`)

| `split` | `generalization` | Recordings | Users | Stages | Role in T.H.A.N.O.S. |
|---|---|---|---|---|---|
| `train` | `none` | 17,136 | 158 train | 23 seen stages | Representation fitting (PCA, NMF, RRR, SupNMF) & deep decoder training |
| `val` | `user` | 1,618 | 15 val | 23 seen stages | Hyperparameter tuning (`k`, `K_pose`, `rank`, `alpha`, `lambda`, LR) |
| `val` | `user_stage` | 332 | 15 val | 6 held-out stages | Validation of unseen-user + unseen-movement generalization |
| `test` | `stage` | 3,539 | 158 train | 6 held-out stages | Within-train-user unseen-stage evaluation |
| `test` | `user` | 2,172 | 20 test | 23 seen stages | Unseen-user seen-stage evaluation & calibration pool (Protocol A) |
| `test` | `user_stage` | 456 | 20 test | 6 held-out stages | **Headline benchmark** (vEMG2Pose 15.63° vs 18.87° static median) |

- **6 Held-Out Stages:** `HandOverHandCountingUpDownFingerWigglingSpreading`, `HookEmHornsOKScissors`, `ShakaVulcanPeace`, `FingerFreeform`, `CountingUpDownFaceSideAway`, `CountingUpDownFingerWigglingSpreading`.
- **Idle/Rest Stage:** `unconstrained` (6,071 recordings — recorded on the idle hand while the opposite hand performs `OneHandedFreeStyle`).
- **Simultaneous Left/Right Blocks:** All 25,253 filenames match `^(.*-recording-\d+)_(left|right)$`: **12,581 simultaneous left+right pairs** plus 91 single-hand blocks.
  - **Critical Multi-Session Fix:** Wilbert's mini `common/protocol.py` grouped blocks using `recording-(\d+)_` because the mini dataset had 1 session. Across 751 sessions, `recording-1` repeats in every session, so `block_key` MUST be `re.sub(r"_(left|right)$", "", filename)` (`{session}-recording-{N}`).

---

## 2. Zero-Disk Colab Pro Streaming Architecture

Google Colab Pro provides ~50–80 GB RAM, ~100–200 GB ephemeral local SSD, and an L4/A100/V100 GPU, which **cannot** download or unpack the 431 GiB `.tar` archive. We solve this cleanly in two stages:

### 2.1 O(1) Random-Access via `tar_index.csv`
1. Because `emg2pose_dataset.tar` is uncompressed and supports HTTP `Range`, Notebook 01 performs a single resumable **512-byte header-hop** scan (`Range: bytes=off-(off+511)`) across the `.tar` archive, advancing by `512 + ceil(size / 512) * 512` after each entry (~8–12 minutes once, checkpointed every 500 entries to Google Drive as `tar_index.csv`, ~2.3 MB).
2. Thereafter, **any of the 25,253 `.hdf5` files can be read directly into RAM in one HTTP Range request** (`Range: bytes={data_offset}-{data_offset+size-1}`) and opened via `h5py.File(io.BytesIO(raw_bytes), "r")` with **zero raw `.tar` or `.hdf5` files stored on disk**.

### 2.2 Wilbert-v2 On-The-Fly DSP & Per-User `.npz` Shards
Each ~18 MB raw recording is filtered immediately in RAM using the exact `notebooks/experiments/01_data_prep/prep.py` v2 pipeline (40× compression: 2,000 Hz → 50 Hz):
- **EMG envelope:** 4th-order Butterworth bandpass (20–450 Hz, zero-phase `sosfiltfilt`) → 60 Hz notch (`Q=30`, `filtfilt`) → full-wave rectification `|x|` → 4th-order Butterworth low-pass (10 Hz, `sosfiltfilt`) → clip `>= 1e-8` → downsample `::40` (50 Hz) → scale by 95th percentile (`p95`). We also store `emg_scale_p95` (scalar) and `emg_ch_p95` `(16,)` per recording so downstream notebooks can test raw-envelope or per-channel scaling without re-downloading.
- **Pose cleaning (v2):** Detect IK failures (`allclose(pose, 0)` or `NaN`), grow failure mask by `±2` frames (`±40 ms`), drop valid stretches `< 25` frames (`< 0.5 s`), and zero-phase 6 Hz low-pass each valid stretch independently.
- **Within-recording split:** First 80% train (`0`), 1 s gap (`-1`, 50 frames), remainder test (`1`).
- **Storage layout on Google Drive (`$DRIVE_ROOT/shards/users/{user_id}.npz`):** ~35–40 MB compressed `float32` per user.

### 2.3 Incremental Cohort Ladder
Upgrading cohorts is purely additive (existing shards are skipped):

| Cohort | Train Users | Val Users | Test Users | Total Users | Approx. Drive Size | Ingest Time |
|---|---|---|---|---|---|---|
| `pilot_55` *(default start)* | 20 (stratified) | 15 (all) | 20 (all) | 55 | ~2.2 GB | ~8 min |
| `balanced_95` | 60 (stratified) | 15 (all) | 20 (all) | 95 | ~3.8 GB | ~15 min |
| `full_193` | 158 (all) | 15 (all) | 20 (all) | 193 | ~7.8 GB | ~35 min |

### 2.4 Streaming Exact Linear Algebra & Bounded-RAM GPU Training
- **Exact Streaming PCA & RRR (`StreamingCovAccumulator`, `StreamingRegressionAccumulator`):** Accumulate sufficient statistics `(N, sum_x, sum_y, XTX, XTY, YTY)` shard-by-shard in `< 200 MB` RAM. Exact eigenvalues/eigenvectors and closed-form Ridge/RRR across all 50M+ frames are mathematically identical to dense SVD/normal equations (`< 1e-10` difference).
- **GPU NMF & Supervised NMF:** PyTorch multiplicative / projected-gradient updates on balanced per-user stratified frames (`~5,000` frames/user = `< 60 MB` VRAM/RAM).
- **Deep 2×2 Temporal Decoders:** Sync needed shards to Colab's local NVMe SSD (`/content/shards_local`) and stream 2-second (100-step @ 50 Hz) valid-pose windows through a bounded LRU shard cache (`< 4 GB` RAM).
- **Secondary Aim (Sampling Rate 2000→125 Hz) & `vemg2pose` Ceiling:** Stream only the required raw 2,000 Hz `.hdf5` recordings on demand via `tar_index.csv` into RAM, discard immediately after evaluation.

---

## 3. Symmetry with Wilbert's Investigation Ladder & Proposal Aims

| Mini Ladder (`notebooks/experiments/`) | Big-Data Suite (`notebooks/big_data/`) | Proposal Aim & Lead | RAM / Compute Budget |
|---|---|---|---|
| `01_data_prep` (Stage 0) | [`01_bigdata_prep`](01_bigdata_prep/01_bigdata_prep.ipynb) | Preprocessing & Protocol | ~2 GB RAM, CPU, ~8–35 min |
| `02` + `03` + `04` (Stages 1–3) | [`02_bigdata_synergies_eigenpostures`](02_bigdata_synergies_eigenpostures/02_bigdata_synergies_eigenpostures.ipynb) | **Aim 1** (Wilbert) + **H5** cross-user stability | < 2 GB RAM, T4/L4 GPU, ~5–12 min |
| `05` + `06` (Stages 4 & 4b) | [`03_bigdata_shared_subspace`](03_bigdata_shared_subspace/03_bigdata_shared_subspace.ipynb) | Stage 4b Shared Subspace + Supervised NMF | < 2 GB RAM, T4/L4 GPU, ~5–10 min |
| `08` + `07b` + `eda/00` (Stage 6) | [`04_bigdata_2x2_bottlenecks`](04_bigdata_2x2_bottlenecks/04_bigdata_2x2_bottlenecks.ipynb) | **Aim 2a** (Naveen): 2×2 Ridge + Deep TDS-GRU + Random Controls + `vemg2pose` ceiling | < 5 GB RAM, L4/A100 GPU, ~20–45 min |
| `08` Task 4 + `07b` transfer | [`05_bigdata_calibration_curves`](05_bigdata_calibration_curves/05_bigdata_calibration_curves.ipynb) | **Aim 2b** (Andres): Calibration curves, AUC, REACT-FiLM, User-Vector, Ring Alignment | < 4 GB RAM, T4/L4 GPU, ~15–25 min |
| `eda/01` + Master Module 4 | [`06_bigdata_hw_ablations`](06_bigdata_hw_ablations/06_bigdata_hw_ablations.ipynb) | **Secondary** (Youssef): 16→4 ch & 2000→125 Hz Pareto frontier | < 3 GB RAM, T4/L4 GPU, ~15–20 min |
| `09_results_summary` | [`07_bigdata_results_summary`](07_bigdata_results_summary/07_bigdata_results_summary.ipynb) | All-stage synthesis & H1 verdict | < 1 GB RAM, CPU, < 1 min |

---

## 4. Scientific Rules & Safeguards
1. **Honest Unit of Replication:** All final statistics (`95%` bootstrap CIs, paired Cohen's $d_z$, Wilcoxon signed-rank tests, and 2×2 repeated-measures ANOVA $\eta_p^2$) are computed over the **`N = 20` independent held-out `test` users** — never over frames, windows, or simultaneous left/right recordings.
2. **Strict Val vs. Test Separation:** Hyperparameters (`k`, `K_pose`, `rank`, `alpha`, `lambda`, decoder training hyperparams) are chosen exclusively on the **15 `val` users** (`val/user` and `val/user_stage`). Test users (`N = 20`) are touched only at final evaluation.
3. **Zero-Leakage Calibration Splits:** `make_user_calibration_splits` never splits a simultaneous left/right block between calibration and evaluation, and always evaluates all budgets `B = [0, 5, 10, 30, 60, 120, 300]` s on the exact same held-out evaluation mask.
4. **Collaborative Result Tracking:** Every notebook saves machine-readable metrics to `notebooks/big_data/results/stageNN_*.json` (and mirrors them on Google Drive), enabling direct team review and synthesis in Notebook 07.
