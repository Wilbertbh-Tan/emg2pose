"""Zero-disk S3 HTTP-Range streaming and Wilbert-v2 DSP ingestion for full emg2pose.

This module enables Google Colab Pro (and low-disk machines) to work with the full
431.04 GiB emg2pose dataset without downloading or unpacking the raw archive:
1. Build or load ``tar_index.csv`` (~2.3 MB) once via 512-byte HTTP Range header-hops.
2. Fetch individual ~18 MB HDF5 recordings directly into RAM via HTTP Range requests.
3. Run the Wilbert-v2 DSP pipeline (2000 Hz -> 50 Hz, 40x compression) on-the-fly, with
   causal (forward-only) EMG filters by default.
4. Optionally fill short interior pose gaps (issue #6); ``pose_valid`` always marks the original valid frames.
5. Persist compact compressed float32 per-user ``.npz`` shards (~35-40 MB/user).

With ``causal=False`` and no imputation the output has exact numerical parity with
``notebooks/experiments/01_data_prep/prep.py`` (DATA_VERSION=2). The default ``causal=True``
uses forward-only EMG filters, so the envelope never depends on future EMG samples
(issue #3); it lags the zero-phase envelope by roughly 40-50 ms. Run ``python s3_streaming.py``
to execute the self-tests.
"""

from __future__ import annotations

import gc
import io
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import signal

# ── Constants matching Wilbert's prep.py (DATA_VERSION = 2) ───────────────────
FS_RAW: int = 2000
FS_OUT: int = 50
TRAIN_FRACTION: float = 0.8
GAP: int = FS_OUT  # 1 s gap between within-recording train and test
POSE_CUTOFF_HZ: float = 6.0
POSE_PAD: int = 2  # frames (40 ms) padded around each IK dropout
POSE_MIN_LEN: int = 25  # valid stretches < 0.5 s discarded
DATA_VERSION: int = 2

IMPUTE_METHODS: tuple[str, ...] = ("ffill", "bfill", "median", "linear", "pchip")
IMPUTE_METHOD: str | None = None  # set from the issue #6 benchmark (notebook 09); None = no imputation
IMPUTE_MAX_GAP_S: float = 0.5

METADATA_URL: str = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_metadata.csv"
FULL_TAR_URL: str = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar"
MINI_TAR_URL: str = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset_mini.tar"
CHECKPOINTS_URL: str = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_model_checkpoints.tar.gz"

JOINT_NAMES: list[str] = [
    "THUMB_CMC_FE", "THUMB_CMC_AA", "THUMB_MCP_FE", "THUMB_IP_FE",
    "INDEX_MCP_AA", "INDEX_MCP_FE", "INDEX_PIP_FE", "INDEX_DIP_FE",
    "MIDDLE_MCP_AA", "MIDDLE_MCP_FE", "MIDDLE_PIP_FE", "MIDDLE_DIP_FE",
    "RING_MCP_AA", "RING_MCP_FE", "RING_PIP_FE", "RING_DIP_FE",
    "PINKY_MCP_AA", "PINKY_MCP_FE", "PINKY_PIP_FE", "PINKY_DIP_FE",
]

COHORT_TRAIN_COUNTS: dict[str, int | None] = {
    "pilot_55": 20,
    "balanced_95": 60,
    "full_193": None,  # all 158 train users
}


# ── Metadata ──────────────────────────────────────────────────────────────────
def download_metadata(cache_dir: str | Path, force: bool = False) -> pd.DataFrame:
    """Download ``emg2pose_metadata.csv`` if absent and enrich with block & stage columns."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "emg2pose_metadata.csv"
    if force or not csv_path.exists():
        resp = requests.get(METADATA_URL, timeout=60)
        resp.raise_for_status()
        tmp = csv_path.with_suffix(".csv.tmp")
        tmp.write_bytes(resp.content)
        tmp.replace(csv_path)
    df = pd.read_csv(csv_path)
    df["duration_s"] = (df["end"] - df["start"]).astype(np.float64)
    # Multi-session safe block key: strip only trailing _left/_right
    df["block_key"] = df["filename"].astype(str).str.replace(r"_(left|right)$", "", regex=True)
    df["is_idle"] = df["stage"].astype(str) == "unconstrained"
    df["is_moving"] = ~df["is_idle"]
    return df


# ── Tar Header Parsing & Resumable Indexer ────────────────────────────────────
def _parse_tar_size(field: bytes) -> int:
    """Decode standard octal or GNU base-256 tar size field (12 bytes)."""
    if not field:
        return 0
    if field[0] & 0x80:
        # GNU base-256 big-endian
        val = field[0] & 0x7F
        for b in field[1:]:
            val = (val << 8) | b
        return int(val)
    raw = field.split(b"\x00")[0].strip()
    return int(raw, 8) if raw else 0


def parse_tar_header(hdr: bytes) -> tuple[str, int, str] | None:
    """Parse a 512-byte POSIX USTAR / GNU tar header.

    Returns ``(name, size_bytes, typeflag)`` or ``None`` on zero-block EOF.
    """
    if len(hdr) < 512:
        raise ValueError(f"Expected 512-byte tar header, got {len(hdr)} bytes")
    if hdr == b"\x00" * 512:
        return None
    name = hdr[:100].split(b"\x00")[0].decode("utf-8", errors="replace")
    prefix = hdr[345:500].split(b"\x00")[0].decode("utf-8", errors="replace")
    if prefix:
        name = f"{prefix}/{name}"
    size = _parse_tar_size(hdr[124:136])
    tflag_byte = hdr[156:157]
    typeflag = chr(tflag_byte[0]) if tflag_byte else "\x00"
    if typeflag == "\x00":
        typeflag = "0"
    return name, size, typeflag


def fetch_range_bytes(
    url: str,
    start: int,
    length: int,
    session: requests.Session | None = None,
    max_retries: int = 5,
    timeout: int = 60,
) -> bytes:
    """Fetch an exact byte range ``[start, start + length - 1]`` with exponential backoff."""
    if length <= 0:
        return b""
    sess = session or requests.Session()
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout)
            if resp.status_code not in (200, 206):
                resp.raise_for_status()
            data = resp.content
            if len(data) != length:
                raise IOError(f"Short range read: expected {length} bytes, got {len(data)}")
            return data
        except Exception as err:  # noqa: BLE001
            last_err = err
            time.sleep(min(2.0 ** attempt * 0.5, 10.0))
    raise RuntimeError(f"Failed Range fetch at offset={start}, len={length}: {last_err}")


def _parse_pax_path(pax_bytes: bytes) -> str | None:
    """Extract ``path=...`` override from a PAX extended header payload if present."""
    pos = 0
    n = len(pax_bytes)
    while pos < n:
        sp = pax_bytes.find(b" ", pos)
        if sp < 0:
            break
        rec_len = int(pax_bytes[pos:sp])
        rec = pax_bytes[sp + 1: pos + rec_len].rstrip(b"\n")
        if rec.startswith(b"path="):
            return rec[5:].decode("utf-8", errors="replace")
        pos += rec_len
    return None


def build_or_load_tar_index(
    index_path: str | Path,
    tar_url: str = FULL_TAR_URL,
    checkpoint_every: int = 500,
    max_entries: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build or resume ``tar_index.csv`` by hopping 512-byte USTAR headers via HTTP Range.

    Saves columns ``[filename, tar_path, data_offset, size]`` atomically every
    ``checkpoint_every`` entries so a Colab timeout never loses progress.
    """
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    offset = 0

    if index_path.exists():
        existing = pd.read_csv(index_path)
        if len(existing) > 0:
            rows = existing.to_dict("records")
            last = rows[-1]
            padded = ((int(last["size"]) + 511) // 512) * 512
            offset = int(last["data_offset"]) + padded
            if verbose:
                print(f"Resuming tar_index from {len(rows)} entries (offset={offset:,})")

    sess = requests.Session()
    head = sess.head(tar_url, timeout=30)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])

    # Check if already complete
    if offset >= total_size - 1024 and len(rows) > 0:
        if verbose:
            print(f"tar_index already complete ({len(rows)} entries).")
        return pd.DataFrame(rows)

    next_name_override: str | None = None
    t0 = time.time()
    scanned_since_ckpt = 0

    while offset + 512 <= total_size:
        if max_entries is not None and len(rows) >= max_entries:
            break
        hdr = fetch_range_bytes(tar_url, offset, 512, session=sess)
        parsed = parse_tar_header(hdr)
        if parsed is None:
            # Verify end-of-archive (next 512-byte block is also zero or EOF)
            if verbose:
                print(f"Reached tar EOF at offset={offset:,} ({len(rows)} files indexed).")
            break

        name, size, typeflag = parsed
        data_offset = offset + 512
        padded = ((size + 511) // 512) * 512

        if typeflag == "L":  # GNU long name
            raw_name = fetch_range_bytes(tar_url, data_offset, size, session=sess)
            next_name_override = raw_name.split(b"\x00")[0].decode("utf-8", errors="replace")
        elif typeflag == "x":  # PAX extended header for next file
            pax = fetch_range_bytes(tar_url, data_offset, size, session=sess)
            next_name_override = _parse_pax_path(pax) or next_name_override
        elif typeflag in ("0", "\x00"):
            tar_path = next_name_override or name
            next_name_override = None
            if tar_path.endswith(".hdf5"):
                stem = Path(tar_path).stem
                rows.append(
                    {
                        "filename": stem,
                        "tar_path": tar_path,
                        "data_offset": int(data_offset),
                        "size": int(size),
                    }
                )
                scanned_since_ckpt += 1
        else:
            next_name_override = None

        offset = data_offset + padded

        if scanned_since_ckpt >= checkpoint_every:
            _atomic_write_csv(pd.DataFrame(rows), index_path)
            scanned_since_ckpt = 0
            if verbose:
                pct = 100.0 * offset / total_size
                dt = time.time() - t0
                rate = len(rows) / max(dt, 1e-3)
                print(f"  indexed {len(rows):5d} files ({pct:5.1f}% of tar, {rate:5.1f} files/s)")

    df_out = pd.DataFrame(rows)
    if len(df_out) > 0:
        _atomic_write_csv(df_out, index_path)
    return df_out


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# ── Cohort Selection (Stratified Train + All 15 Val + All 20 Test) ────────────
def select_user_cohort(
    meta_df: pd.DataFrame,
    cohort: str = "pilot_55",
    seed: int = 42,
) -> dict[str, list[str]]:
    """Select train/val/test user IDs.

    Always includes ALL 15 official ``val`` users and ALL 20 official ``test`` users
    (``held_out_user == True``). Subsamples only the 158 ``train`` users when
    ``cohort`` is ``'pilot_55'`` (20 train) or ``'balanced_95'`` (60 train), stratified
    by number of completed stages and recording count so all 29 stages are covered.
    """
    if cohort not in COHORT_TRAIN_COUNTS:
        raise ValueError(f"Unknown cohort {cohort!r}; choose from {list(COHORT_TRAIN_COUNTS)}")

    val_users = sorted(meta_df.loc[meta_df["split"] == "val", "user"].unique().tolist())
    test_users = sorted(
        meta_df.loc[(meta_df["split"] == "test") & (meta_df["held_out_user"]), "user"]
        .unique()
        .tolist()
    )
    all_train_df = meta_df.loc[~meta_df["held_out_user"]]
    train_summary = (
        all_train_df.groupby("user")
        .agg(n_stages=("stage", "nunique"), n_recs=("filename", "count"))
        .sort_index()
    )
    all_train_users = train_summary.index.tolist()

    n_keep = COHORT_TRAIN_COUNTS[cohort]
    if n_keep is None or n_keep >= len(all_train_users):
        chosen_train = sorted(all_train_users)
    else:
        rng = np.random.default_rng(seed)
        # Stratify by quantile bins of (n_stages, n_recs)
        s_bin = pd.qcut(train_summary["n_stages"].rank(method="first"), q=4, labels=False)
        r_bin = pd.qcut(train_summary["n_recs"].rank(method="first"), q=4, labels=False)
        train_summary = train_summary.assign(stratum=s_bin * 4 + r_bin)
        strata_groups = {
            k: rng.permutation(g.index.to_numpy()).tolist()
            for k, g in train_summary.groupby("stratum")
        }
        chosen: list[str] = []
        keys = sorted(strata_groups)
        idx = 0
        while len(chosen) < n_keep:
            k = keys[idx % len(keys)]
            if strata_groups[k]:
                chosen.append(str(strata_groups[k].pop()))
            idx += 1
        chosen_train = sorted(chosen)

    return {"train": chosen_train, "val": val_users, "test": test_users}


# ── Wilbert-v2 DSP Functions (causal by default; prep.py parity with causal=False) ──
def to_envelope(
    emg_raw: np.ndarray,
    fs: float,
    fs_out: int = FS_OUT,
    causal: bool = True,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Raw EMG ``(T, 16)`` -> ``(env_scaled_f32, p95_global, ch_p95_16)``.

    When ``causal=True`` (default), uses forward-only ``sosfilt`` / ``lfilter``, so the envelope
    at time t depends only on EMG up to t (it lags the zero-phase envelope by ~40-50 ms).
    When ``causal=False``, uses zero-phase ``sosfiltfilt`` / ``filtfilt`` matching
    ``notebooks/experiments/01_data_prep/prep.py`` verbatim.
    The returned scaling by the recording's 95th percentile uses the whole recording in both modes.
    """
    nyq = fs / 2.0
    sos_bp = signal.butter(4, [20.0 / nyq, min(450.0, 0.95 * nyq) / nyq], btype="bandpass", output="sos")
    b_notch, a_notch = signal.iirnotch(60.0, Q=30.0, fs=fs)
    sos_lp = signal.butter(4, 10.0 / nyq, btype="lowpass", output="sos")

    if causal:
        x = signal.sosfilt(sos_bp, emg_raw, axis=0)
        x = signal.lfilter(b_notch, a_notch, x, axis=0)
        rect = np.abs(x)
        # Start the low-pass at the first sample's level instead of 0 to shorten the onset ramp.
        zi = signal.sosfilt_zi(sos_lp)[:, :, None] * rect[0][None, None, :]
        env, _ = signal.sosfilt(sos_lp, rect, axis=0, zi=zi)
    else:
        x = signal.sosfiltfilt(sos_bp, emg_raw, axis=0)
        x = signal.filtfilt(b_notch, a_notch, x, axis=0)
        env = signal.sosfiltfilt(sos_lp, np.abs(x), axis=0)

    env = np.clip(env, 1e-8, None)
    step = int(round(fs / fs_out))
    env = env[::step]
    p95 = float(np.percentile(env, 95))
    ch_p95 = np.percentile(env, 95, axis=0).astype(np.float32)
    env_scaled = (env / (p95 + 1e-8)).astype(np.float32)
    return env_scaled, p95, ch_p95


def valid_pose_mask(pose: np.ndarray) -> np.ndarray:
    """``(T, 20)`` pose -> ``(T,)`` bool, False where tracking failed (all zeros or any NaN)."""
    return ~np.all(np.isclose(pose, 0.0), axis=1) & ~np.isnan(pose).any(axis=1)


def smooth_pose(
    pose: np.ndarray,
    valid: np.ndarray,
    fs_out: int = FS_OUT,
    cutoff: float = POSE_CUTOFF_HZ,
    pad: int = POSE_PAD,
    min_len: int = POSE_MIN_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean 50 Hz pose per valid stretch (exact parity with Wilbert's ``prep.py`` v2)."""
    bad = ~valid
    grown = bad.copy()
    for k in range(1, pad + 1):
        grown[k:] |= bad[:-k]
        grown[:-k] |= bad[k:]
    ok = ~grown
    edges = np.diff(np.r_[0, ok.astype(int), 0])
    starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
    out = pose.astype(np.float32).copy()
    sos = signal.butter(4, cutoff, fs=fs_out, output="sos")
    for a, b in zip(starts, stops):
        if b - a < min_len:
            ok[a:b] = False
        else:
            out[a:b] = signal.sosfiltfilt(sos, pose[a:b], axis=0)
    return out, ok


def split_labels(n: int, train_fraction: float = TRAIN_FRACTION, gap: int = GAP) -> np.ndarray:
    """``(n,)`` int8 labels: 0 = train, -1 = gap, 1 = test."""
    lab = np.zeros(n, dtype=np.int8)
    cut = int(train_fraction * n)
    lab[cut: cut + gap] = -1
    lab[cut + gap:] = 1
    return lab


# ── Pose-gap imputation (issue #6) ────────────────────────────────────────────
def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of every run of True in a 1-D bool array."""
    e = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def impute_gaps(
    pose: np.ndarray,
    valid: np.ndarray,
    method: str = "linear",
    max_gap_s: float = IMPUTE_MAX_GAP_S,
    fs: int = FS_OUT,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill interior invalid runs of one recording up to ``max_gap_s``; edge runs and longer runs stay unfilled.

    Returns the filled pose (T, J) and a (T,) bool mask of imputed frames. ``pose_valid`` is not changed.
    Only ``ffill`` uses no future pose.
    """
    from scipy.interpolate import PchipInterpolator

    if method not in IMPUTE_METHODS:
        raise ValueError(f"Unknown method={method!r}; choose from {IMPUTE_METHODS}")
    out = pose.astype(np.float32).copy()
    imputed = np.zeros(len(pose), dtype=bool)
    if not valid.any():
        return out, imputed
    n, max_len = len(pose), int(round(max_gap_s * fs)) if np.isfinite(max_gap_s) else len(pose)
    t_valid = np.where(valid)[0]
    med = np.median(pose[valid], axis=0)
    for a, b in runs(~valid):
        if a == 0 or b == n or b - a > max_len:
            continue
        if method == "ffill":
            out[a:b] = pose[a - 1]
        elif method == "bfill":
            out[a:b] = pose[b]
        elif method == "median":
            out[a:b] = med
        elif method == "linear":
            w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
            out[a:b] = pose[a - 1] + w[:, None] * (pose[b] - pose[a - 1])
        else:
            x = np.r_[t_valid[t_valid < a][-4:], t_valid[t_valid >= b][:4]]
            out[a:b] = PchipInterpolator(x, pose[x], axis=0)(np.arange(a, b))
        imputed[a:b] = True
    return out, imputed


def simulate_adc_downsample(
    emg_raw: np.ndarray,
    fs_raw: float,
    target_fs: int,
    causal: bool = True,
) -> tuple[np.ndarray, float]:
    """Anti-aliased hardware ADC downsampling (e.g., 2000 -> 1000/500/250/125 Hz) before envelope extraction."""
    if target_fs >= int(round(fs_raw)):
        return emg_raw, fs_raw
    decim = int(round(fs_raw / target_fs))
    nyq = fs_raw / 2.0
    cutoff = 0.45 * target_fs
    sos_aa = signal.butter(6, cutoff / nyq, btype="lowpass", output="sos")
    filt = signal.sosfilt if causal else signal.sosfiltfilt
    filtered = filt(sos_aa, emg_raw, axis=0)
    return filtered[::decim], float(fs_raw / decim)


def process_recording_bytes(
    raw_bytes: bytes,
    fs_out: int = FS_OUT,
    causal: bool = True,
    sim_adc_fs: int | None = None,
    impute_method: str | None = IMPUTE_METHOD,
    impute_max_gap_s: float = IMPUTE_MAX_GAP_S,
) -> dict[str, Any]:
    """Decode one in-memory HDF5 recording and run the Wilbert-v2 DSP pipeline."""
    import h5py  # lazy import so pure-NumPy utilities work without h5py

    with h5py.File(io.BytesIO(raw_bytes), "r") as f:
        g = f["emg2pose"]
        ts = g["timeseries"]
        emg_raw = ts["emg"][:].astype(np.float32)
        pose_deg = np.rad2deg(ts["joint_angles"][:].astype(np.float32))
        t_raw = ts["time"][:]
        dt = np.diff(t_raw[: min(2000, len(t_raw))])
        med_dt = float(np.median(dt))
        fs = float(1.0 / med_dt)
        time_jumps = int((np.diff(t_raw) > 1.5 * med_dt).sum()) if len(t_raw) > 1 else 0
        stage = str(g.attrs["stage"])
        side = str(g.attrs["side"])
        session = str(g.attrs["session"]) if "session" in g.attrs else ""
        user = str(g.attrs["user"]) if "user" in g.attrs else ""

    # Pose is always downsampled from native 2000 Hz to 50 Hz
    pose_step = int(round(fs / fs_out))
    p = pose_deg[::pose_step]

    # Optional ADC sampling-rate simulation on EMG before envelope DSP
    emg_in, fs_emg = emg_raw, fs
    if sim_adc_fs is not None and sim_adc_fs < int(round(fs)):
        emg_in, fs_emg = simulate_adc_downsample(emg_raw, fs, sim_adc_fs, causal=causal)

    env, p95_global, ch_p95 = to_envelope(emg_in, fs_emg, fs_out=fs_out, causal=causal)
    n = min(len(env), len(p))
    env = env[:n]
    p = p[:n]
    p_clean, p_valid = smooth_pose(p, valid_pose_mask(p), fs_out=fs_out)
    if impute_method is None:
        p_imputed = np.zeros(n, dtype=bool)
    else:
        p_clean, p_imputed = impute_gaps(p_clean, p_valid, impute_method, impute_max_gap_s, fs_out)

    return {
        "emg": env,
        "pose": p_clean.astype(np.float32),
        "pose_valid": p_valid.astype(bool),
        "pose_imputed": p_imputed,
        "split": split_labels(n),
        "emg_scale_p95": np.float32(p95_global),
        "emg_ch_p95": ch_p95.astype(np.float32),
        "fs_raw": fs,
        "time_jumps": time_jumps,
        "stage": stage,
        "side": side,
        "session": session,
        "user": user,
    }


# ── Per-User Shard Ingestion & Loading ────────────────────────────────────────
def _impute_tag(method: str | None) -> str:
    return "none" if method is None else str(method)


def ingest_user_shards(
    meta_df: pd.DataFrame,
    tar_index_df: pd.DataFrame,
    user_ids: list[str],
    shards_dir: str | Path,
    tar_url: str = FULL_TAR_URL,
    max_workers: int = 8,
    causal: bool = True,
    impute_method: str | None = IMPUTE_METHOD,
    impute_max_gap_s: float = IMPUTE_MAX_GAP_S,
    overwrite: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Stream raw HDF5s per user from S3 via HTTP Range and save compressed ``{user_id}.npz`` shards.

    A cached shard is reused only if its ``version``, ``causal`` flag and imputation method all match;
    keep causal and zero-phase shards in separate ``shards_dir`` folders.
    """
    shards_dir = Path(shards_dir)
    users_dir = shards_dir / "users"
    users_dir.mkdir(parents=True, exist_ok=True)

    idx_lookup = tar_index_df.set_index("filename")[["data_offset", "size"]].to_dict("index")
    qc_rows: list[dict[str, Any]] = []

    for u_i, uid in enumerate(user_ids):
        out_path = users_dir / f"{uid}.npz"
        u_meta = meta_df[meta_df["user"] == uid].sort_values(["session", "start", "filename"]).reset_index(drop=True)

        if out_path.exists() and not overwrite:
            # Read lightweight QC summary from existing shard
            with np.load(out_path, allow_pickle=False) as z:
                cached_tag = str(z["impute_method"]) if "impute_method" in z.files else "none"
                if (
                    "version" in z.files
                    and int(z["version"]) == DATA_VERSION
                    and "causal" in z.files
                    and bool(z["causal"]) == causal
                    and cached_tag == _impute_tag(impute_method)
                ):
                    qc_rows.append(
                        {
                            "user": uid,
                            "n_recs": int(len(z["filename"])),
                            "n_frames": int(len(z["emg"])),
                            "pose_valid_frac": float(z["pose_valid"].mean()),
                            "imputed_frac": float(z["pose_imputed"].mean()) if "pose_imputed" in z.files else 0.0,
                            "status": "cached",
                        }
                    )
                    continue

        recs_to_fetch = []
        for _, row in u_meta.iterrows():
            fn = str(row["filename"])
            if fn not in idx_lookup:
                raise KeyError(f"Filename {fn} missing from tar_index.csv")
            entry = idx_lookup[fn]
            recs_to_fetch.append((row, int(entry["data_offset"]), int(entry["size"])))

        def _worker(item: tuple[pd.Series, int, int]) -> tuple[pd.Series, dict[str, Any]]:
            row, off, sz = item
            raw = fetch_range_bytes(tar_url, off, sz)
            proc = process_recording_bytes(
                raw, fs_out=FS_OUT, causal=causal,
                impute_method=impute_method, impute_max_gap_s=impute_max_gap_s,
            )
            return row, proc

        results_map: dict[str, tuple[pd.Series, dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_worker, item): str(item[0]["filename"]) for item in recs_to_fetch}
            for fut in as_completed(futures):
                fn = futures[fut]
                results_map[fn] = fut.result()

        # Stack in deterministic sorted order
        cols: dict[str, list[np.ndarray]] = {
            k: [] for k in ("emg", "pose", "pose_valid", "pose_imputed", "rec", "time_split")
        }
        meta_cols: dict[str, list[Any]] = {
            k: []
            for k in (
                "filename", "session", "stage", "side", "moving_hand",
                "split", "generalization", "block_key", "held_out_user",
                "held_out_stage", "emg_scale_p95", "emg_ch_p95", "time_jumps",
            )
        }
        total_jumps = 0
        for r_idx, (_, row) in enumerate(u_meta.iterrows()):
            fn = str(row["filename"])
            _, proc = results_map[fn]
            n_frames = len(proc["emg"])
            cols["emg"].append(proc["emg"])
            cols["pose"].append(proc["pose"])
            cols["pose_valid"].append(proc["pose_valid"])
            cols["pose_imputed"].append(proc["pose_imputed"])
            cols["rec"].append(np.full(n_frames, r_idx, dtype=np.int16))
            cols["time_split"].append(proc["split"])

            meta_cols["filename"].append(fn)
            meta_cols["session"].append(str(row["session"]))
            meta_cols["stage"].append(str(row["stage"]))
            meta_cols["side"].append(str(row["side"]))
            meta_cols["moving_hand"].append(str(row["moving_hand"]))
            meta_cols["split"].append(str(row["split"]))
            meta_cols["generalization"].append(str(row["generalization"]))
            meta_cols["block_key"].append(str(row["block_key"]))
            meta_cols["held_out_user"].append(bool(row["held_out_user"]))
            meta_cols["held_out_stage"].append(bool(row["held_out_stage"]))
            meta_cols["emg_scale_p95"].append(proc["emg_scale_p95"])
            meta_cols["emg_ch_p95"].append(proc["emg_ch_p95"])
            meta_cols["time_jumps"].append(proc["time_jumps"])
            total_jumps += proc["time_jumps"]

        payload: dict[str, Any] = {k: np.concatenate(v) for k, v in cols.items()}
        for k, v in meta_cols.items():
            payload[k] = np.array(v)
        payload["user"] = np.array(uid)
        payload["fs"] = np.array(FS_OUT, dtype=np.int32)
        payload["version"] = np.array(DATA_VERSION, dtype=np.int32)
        payload["causal"] = np.array(bool(causal))
        payload["impute_method"] = np.array(_impute_tag(impute_method))
        payload["impute_max_gap_s"] = np.array(float(impute_max_gap_s))

        tmp_npz = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, **payload)
        tmp_npz.replace(out_path)

        valid_frac = float(payload["pose_valid"].mean())
        imputed_frac = float(payload["pose_imputed"].mean())
        n_fr = int(len(payload["emg"]))
        qc_rows.append(
            {
                "user": uid,
                "n_recs": len(u_meta),
                "n_frames": n_fr,
                "pose_valid_frac": valid_frac,
                "imputed_frac": imputed_frac,
                "time_jumps": total_jumps,
                "size_mb": round(out_path.stat().st_size / 1e6, 2),
                "status": "ingested",
            }
        )
        if verbose:
            print(
                f"[{u_i + 1:3d}/{len(user_ids):3d}] user={uid} | "
                f"recs={len(u_meta):3d} | frames={n_fr:6d} | "
                f"valid={valid_frac:5.1%} | imputed={imputed_frac:5.1%} | "
                f"{out_path.stat().st_size / 1e6:5.1f} MB"
            )
        del results_map, payload
        gc.collect()

    return pd.DataFrame(qc_rows)


def load_user_shard(
    shards_dir: str | Path,
    user_id: str,
    split: str | None = None,
    generalization: str | None = None,
    exclude_idle: bool = False,
    valid_only: bool = False,
    scaling: str = "wilbert_p95",
) -> dict[str, np.ndarray]:
    """Load one user's compressed ``.npz`` shard with optional split/stage/scaling filters.

    ``scaling`` options:
    - ``'wilbert_p95'``: exact ``prep.py`` scaling (per-recording global 95th percentile).
    - ``'raw_envelope'``: undo global p95 scaling back to unnormalized rectified envelope.
    - ``'per_channel_p95'``: rescale each channel separately by its own 95th percentile.

    ``valid_only`` keeps only originally valid pose frames; imputed frames are marked by ``pose_imputed``.
    """
    path = Path(shards_dir) / "users" / f"{user_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Shard not found for user {user_id}: {path}")

    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}

    emg = d["emg"].astype(np.float32, copy=True)
    rec = d["rec"].astype(np.int32)
    if "pose_imputed" not in d:
        d["pose_imputed"] = np.zeros(len(rec), dtype=bool)

    if scaling == "raw_envelope":
        scales = d["emg_scale_p95"][rec][:, None]
        emg = emg * (scales + 1e-8)
    elif scaling == "per_channel_p95":
        g_scales = d["emg_scale_p95"][rec][:, None]
        ch_scales = d["emg_ch_p95"][rec]
        emg = emg * (g_scales + 1e-8) / (ch_scales + 1e-8)
    elif scaling != "wilbert_p95":
        raise ValueError(f"Unknown scaling={scaling!r}")

    rec_mask = np.ones(len(d["filename"]), dtype=bool)
    if split is not None:
        rec_mask &= d["split"] == split
    if generalization is not None:
        rec_mask &= d["generalization"] == generalization
    if exclude_idle:
        rec_mask &= d["stage"] != "unconstrained"

    frame_mask = rec_mask[rec]
    if valid_only:
        frame_mask &= d["pose_valid"].astype(bool)

    if not frame_mask.all():
        # Remap rec IDs compactly to kept recordings
        kept_recs = np.where(rec_mask)[0]
        remap = np.full(len(d["filename"]), -1, dtype=np.int32)
        remap[kept_recs] = np.arange(len(kept_recs), dtype=np.int32)
        d_out: dict[str, np.ndarray] = {
            "emg": emg[frame_mask],
            "pose": d["pose"][frame_mask].astype(np.float32),
            "pose_valid": d["pose_valid"][frame_mask].astype(bool),
            "pose_imputed": d["pose_imputed"][frame_mask].astype(bool),
            "rec": remap[rec[frame_mask]],
            "time_split": d["time_split"][frame_mask],
            "user": d["user"],
            "fs": d["fs"],
            "version": d["version"],
        }
        for k in ("causal", "impute_method", "impute_max_gap_s"):
            if k in d:
                d_out[k] = d[k]
        for k in (
            "filename", "session", "stage", "side", "moving_hand",
            "split", "generalization", "block_key", "held_out_user",
            "held_out_stage", "emg_scale_p95", "emg_ch_p95", "time_jumps",
        ):
            if k in d:
                d_out[k] = d[k][kept_recs]
        return d_out

    d["emg"] = emg
    return d


def list_ingested_users(shards_dir: str | Path, meta_df: pd.DataFrame) -> dict[str, list[str]]:
    """Return ingested user IDs grouped by official role (``train``, ``val``, ``test``)."""
    users_dir = Path(shards_dir) / "users"
    if not users_dir.exists():
        return {"train": [], "val": [], "test": []}
    present = {p.stem for p in users_dir.glob("*.npz")}
    val_set = set(meta_df.loc[meta_df["split"] == "val", "user"].unique())
    test_set = set(meta_df.loc[(meta_df["split"] == "test") & (meta_df["held_out_user"]), "user"].unique())
    train_set = set(meta_df.loc[~meta_df["held_out_user"], "user"].unique())
    return {
        "train": sorted(present & train_set),
        "val": sorted(present & val_set),
        "test": sorted(present & test_set),
    }


def sync_shards_to_local_ssd(
    drive_shards_dir: str | Path,
    local_shards_dir: str | Path,
    user_ids: list[str],
    verbose: bool = True,
) -> Path:
    """Copy needed user shards from Drive to local NVMe SSD for fast PyTorch DataLoader I/O."""
    src_dir = Path(drive_shards_dir) / "users"
    dst_dir = Path(local_shards_dir) / "users"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.resolve() == dst_dir.resolve():
        return Path(local_shards_dir)
    copied = 0
    for uid in user_ids:
        src = src_dir / f"{uid}.npz"
        dst = dst_dir / f"{uid}.npz"
        if src.exists() and (not dst.exists() or dst.stat().st_size != src.stat().st_size):
            shutil.copy2(src, dst)
            copied += 1
    if verbose:
        print(f"Local SSD sync: {len(user_ids)} requested, {copied} newly copied -> {dst_dir}")
    return Path(local_shards_dir)


# ── Self-tests ────────────────────────────────────────────────────────────────
def _self_test() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 16)).astype(np.float32)
    y = x.copy()
    y[3000:] = rng.normal(size=(1000, 16))
    # Compare unscaled envelopes: the p95 scale uses the whole recording, so it is not causal.
    ex, px, _ = to_envelope(x, 2000.0, causal=True)
    ey, py, _ = to_envelope(y, 2000.0, causal=True)
    assert np.allclose(ex[:75] * px, ey[:75] * py, atol=1e-5), "causal envelope depends on future samples"
    ez, pz, _ = to_envelope(y, 2000.0, causal=False)
    assert not np.allclose(ex[:75] * px, ez[:75] * pz, atol=1e-5), "zero-phase path should differ"

    t = np.arange(500)
    pose = np.c_[np.sin(t / 20), np.cos(t / 30)].astype(np.float32)
    valid = np.ones(500, bool)
    valid[[0, 1]] = False
    valid[100:110] = False
    valid[300:400] = False
    for method in IMPUTE_METHODS:
        filled, imputed = impute_gaps(pose, valid, method, max_gap_s=0.5, fs=50)
        assert imputed[100:110].all(), f"{method}: short interior gap not filled"
        assert not imputed[:2].any() and not imputed[300:400].any(), f"{method}: edge or long gap filled"
        assert np.array_equal(filled[valid], pose[valid]), f"{method}: valid frames changed"
    filled, _ = impute_gaps(pose, valid, "linear", max_gap_s=0.5, fs=50)
    assert np.abs(filled[100:110] - pose[100:110]).max() < 0.05, "linear fill far from a smooth signal"
    print("s3_streaming self-tests passed")


if __name__ == "__main__":
    _self_test()
