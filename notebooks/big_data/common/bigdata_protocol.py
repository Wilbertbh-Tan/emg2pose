"""Evaluation protocol, exact streaming linear algebra, and user-level statistics for big_data.

Extends ``notebooks/experiments/common/protocol.py`` to 193 users and 751 sessions:
1. Multi-session safe block keys (``{session}-recording-{N}``).
2. Exact streaming PCA, Ridge, and Reduced-Rank Regression (RRR) over 50M+ frames in <200 MB RAM.
3. User-level statistical inference (bootstrap CIs, paired Cohen's d_z, Wilcoxon signed-rank,
   and valid 2x2 repeated-measures ANOVA over N independent held-out test users).
4. Zero-leakage cross-user calibration splits (Protocol A: seen->unseen stages; Protocol B: cross-session).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment

EPS: float = 1e-10


# ── Multi-Session Block Keys & Feature Helpers ────────────────────────────────
def block_key_of_filename(filename: np.ndarray | Sequence[str]) -> np.ndarray:
    """Return unique simultaneous-recording block key per filename across all 751 sessions."""
    return np.array([re.sub(r"_(left|right)$", "", str(f)) for f in filename])


def log_emg(emg: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Log-transformed EMG envelope (stabilizes multiplicative signal-dependent noise)."""
    return np.log(np.clip(emg, 0.0, None) + eps).astype(np.float32)


def lag_features(X: np.ndarray, rec: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """Stack causal lagged copies ``[X(t - lag_0), X(t - lag_1), ...]`` safely within recordings.

    Matches ``ref05.lag_features`` / ``ref06.lag_features``: clamps at the first frame
    of each recording so no data ever leaks across recording boundaries.
    """
    t = np.arange(len(X))
    is_start = np.r_[True, rec[1:] != rec[:-1]]
    first = np.maximum.accumulate(np.where(is_start, t, 0))
    blocks = []
    for lag in lags:
        if lag == 0:
            blocks.append(X)
        else:
            blocks.append(X[np.maximum(t - int(lag), first)])
    return np.concatenate(blocks, axis=1)


# ── Exact Streaming Linear Algebra (<200 MB RAM for 50M+ frames) ──────────────
class StreamingCovAccumulator:
    """Accumulates exact sufficient statistics ``(N, sum_x, X^T X)`` for exact streaming PCA."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.n: int = 0
        self.sum_x = np.zeros(self.dim, dtype=np.float64)
        self.xtx = np.zeros((self.dim, self.dim), dtype=np.float64)

    def update(self, X: np.ndarray) -> None:
        if len(X) == 0:
            return
        X64 = np.asarray(X, dtype=np.float64)
        self.n += X64.shape[0]
        self.sum_x += X64.sum(axis=0)
        self.xtx += X64.T @ X64

    def finalize(self) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(n, mean, cov, eigvals_desc, comps_rows_desc)`` matching ``ref02.pca_fit``."""
        if self.n < 2:
            raise ValueError(f"Need at least 2 samples to compute covariance, got {self.n}")
        mean = self.sum_x / self.n
        centered_xtx = self.xtx - self.n * np.outer(mean, mean)
        cov = centered_xtx / (self.n - 1)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        comps = eigvecs[:, order].T  # (dim, dim), rows are PCs
        # Deterministic sign convention matching ref02.pca_fit
        signs = np.sign(comps[np.arange(self.dim), np.abs(comps).argmax(axis=1)])
        signs[signs == 0] = 1.0
        comps = comps * signs[:, None]
        return self.n, mean, cov, eigvals, comps


class StreamingRegressionAccumulator:
    """Accumulates exact sufficient statistics for streaming Ridge & Reduced-Rank Regression."""

    def __init__(self, d_in: int, d_out: int) -> None:
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n: int = 0
        self.sum_x = np.zeros(self.d_in, dtype=np.float64)
        self.sum_y = np.zeros(self.d_out, dtype=np.float64)
        self.xtx = np.zeros((self.d_in, self.d_in), dtype=np.float64)
        self.xty = np.zeros((self.d_in, self.d_out), dtype=np.float64)
        self.yty = np.zeros((self.d_out, self.d_out), dtype=np.float64)

    def update(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) == 0:
            return
        X64 = np.asarray(X, dtype=np.float64)
        Y64 = np.asarray(Y, dtype=np.float64)
        self.n += X64.shape[0]
        self.sum_x += X64.sum(axis=0)
        self.sum_y += Y64.sum(axis=0)
        self.xtx += X64.T @ X64
        self.xty += X64.T @ Y64
        self.yty += Y64.T @ Y64

    def centered_moments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.n < 2:
            raise ValueError(f"Need >= 2 samples, got {self.n}")
        x_mean = self.sum_x / self.n
        y_mean = self.sum_y / self.n
        xc_txc = self.xtx - self.n * np.outer(x_mean, x_mean)
        xc_tyc = self.xty - self.n * np.outer(x_mean, y_mean)
        yc_tyc = self.yty - self.n * np.outer(y_mean, y_mean)
        xc_txc = 0.5 * (xc_txc + xc_txc.T)
        yc_tyc = 0.5 * (yc_tyc + yc_tyc.T)
        return x_mean, y_mean, xc_txc, xc_tyc, yc_tyc

    def fit_ridge(self, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact closed-form Ridge ``(B, x_mean, y_mean)`` where ``Y_hat = (X - x_mean) @ B + y_mean``."""
        x_mean, y_mean, xc_txc, xc_tyc, _ = self.centered_moments()
        B = np.linalg.solve(xc_txc + alpha * np.eye(self.d_in), xc_tyc)
        return B, x_mean, y_mean

    def fit_rrr(
        self, rank: int, alpha: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact Reduced-Rank Regression matching ``ref06.rrr_fit``.

        Uses the identity ``(Xc @ B)^T (Xc @ B) = B^T (Xc^T Xc) B`` so top-``rank``
        right singular vectors of ``Xc @ B`` are the top-``rank`` eigenvectors of
        ``B^T @ xc_txc @ B`` — exact without storing ``Xc @ B`` in memory!

        Returns ``(B_r, x_mean, y_mean, Q_emg (d_in, rank), V_pose (d_out, rank))``.
        """
        x_mean, y_mean, xc_txc, xc_tyc, _ = self.centered_moments()
        B = np.linalg.solve(xc_txc + alpha * np.eye(self.d_in), xc_tyc)
        gram = B.T @ xc_txc @ B
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][:rank]
        V = eigvecs[:, order]
        # Fix deterministic sign on V columns
        for j in range(V.shape[1]):
            k = int(np.argmax(np.abs(V[:, j])))
            if V[k, j] < 0:
                V[:, j] *= -1.0
        B_r = B @ V @ V.T
        U, _, _ = np.linalg.svd(B_r, full_matrices=False)
        Q_emg = U[:, :rank]
        return B_r, x_mean, y_mean, Q_emg, V


# ── Metrics, Baselines, Nulls & Subspace Geometry ─────────────────────────────
def angular_error_deg(Y: np.ndarray, Y_hat: np.ndarray) -> float:
    """Mean absolute joint-angle error in degrees across all joints and frames."""
    return float(np.mean(np.abs(Y - Y_hat)))


def r2_score(Y: np.ndarray, Y_hat: np.ndarray) -> float:
    """Uniform-average R² across columns."""
    ss_res = np.sum((Y - Y_hat) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0) + EPS
    return float(np.mean(1.0 - ss_res / ss_tot))


def vaf_uncentred(X: np.ndarray, X_hat: np.ndarray) -> float:
    """Uncentred Variance Accounted For in % (standard for non-negative NMF)."""
    return float(100.0 * (1.0 - np.sum((X - X_hat) ** 2) / (np.sum(X**2) + EPS)))


def vaf_centred(X: np.ndarray, X_hat: np.ndarray) -> float:
    """Centred Variance Accounted For in % (fair comparison between NMF and PCA)."""
    Xc = X - X.mean(axis=0)
    return float(100.0 * (1.0 - np.sum((X - X_hat) ** 2) / (np.sum(Xc**2) + EPS)))


def per_channel_vaf(X: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    """Uncentred VAF (%) per channel ``(D,)``."""
    num = np.sum((X - X_hat) ** 2, axis=0)
    den = np.sum(X**2, axis=0) + EPS
    return 100.0 * (1.0 - num / den)


def random_nonnegative_basis(k: int, D: int, seed: int = 0) -> np.ndarray:
    """``(k, D)`` random non-negative unit-norm rows (NMF null control)."""
    W = np.random.default_rng(seed).random((k, D))
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + EPS)


def random_orthonormal_basis(k: int, D: int, seed: int = 0) -> np.ndarray:
    """``(k, D)`` random orthonormal rows (PCA/RRR null control)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(D, k)))
    return Q.T


def principal_angles_deg(Qa: np.ndarray, Qb: np.ndarray) -> np.ndarray:
    """Principal angles in degrees (ascending) between column spaces of ``Qa`` and ``Qb``."""
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def hungarian_cosine_match(W1: np.ndarray, W2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match rows of ``W1`` and ``W2`` via Hungarian algorithm maximizing cosine similarity."""
    A = W1 / (np.linalg.norm(W1, axis=1, keepdims=True) + EPS)
    B = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + EPS)
    S = A @ B.T
    rows, cols = linear_sum_assignment(-S)
    order = cols[np.argsort(rows)]
    return S[np.arange(len(order)), order], order


def channel_ring_variants(W: np.ndarray) -> list[np.ndarray]:
    """All 32 cyclic rotations + mirror reversals of the 16-electrode wristband."""
    out: list[np.ndarray] = []
    for Wv in (W, W[:, ::-1]):
        for s in range(W.shape[1]):
            out.append(np.roll(Wv, s, axis=1))
    return out


def best_ring_aligned_cosine(W1: np.ndarray, W2: np.ndarray) -> tuple[float, int, bool]:
    """Return ``(best_mean_cosine, best_shift, best_reversed)`` over 32 ring alignments."""
    best_sim = -1.0
    best_shift = 0
    best_rev = False
    for rev_idx, Wv in enumerate((W2, W2[:, ::-1])):
        for s in range(W2.shape[1]):
            V = np.roll(Wv, s, axis=1)
            sims, _ = hungarian_cosine_match(W1, V)
            m = float(sims.mean())
            if m > best_sim:
                best_sim = m
                best_shift = s
                best_rev = bool(rev_idx == 1)
    return best_sim, best_shift, best_rev


def circular_shift_null(
    X: np.ndarray,
    rec: np.ndarray,
    rng: np.random.Generator,
    min_shift_s: float = 5.0,
    fs: int = 50,
) -> np.ndarray:
    """Break EMG-pose alignment by circularly shifting each recording >= ``min_shift_s``."""
    out = X.copy()
    lo = int(min_shift_s * fs)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]
        n = len(idx)
        if n <= 2 * lo:
            shift = n // 2
        else:
            shift = int(rng.integers(lo, n - lo))
        out[idx] = np.roll(X[idx], shift, axis=0)
    return out


# ── Honest User-Level Statistical Inference ───────────────────────────────────
def user_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and (1 - alpha) percentile bootstrap CI across independent users."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(boots, alpha / 2.0)), float(np.quantile(boots, 1.0 - alpha / 2.0))


def paired_user_stats(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired comparison ``(a - b)`` over independent users: mean diff, 95% CI, Cohen's dz, Wilcoxon p."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ok = ~(np.isnan(xa) | np.isnan(xb))
    diff = xa[ok] - xb[ok]
    n = len(diff)
    mean_d, lo, hi = user_bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    dz = float(mean_d / sd) if sd > 1e-12 else 0.0
    if n >= 5 and np.any(diff != 0):
        _, p_val = stats.wilcoxon(diff)
        p_val = float(p_val)
    else:
        p_val = float("nan")
    return {
        "n_users": int(n),
        "mean_diff": float(mean_d),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "cohens_dz": float(dz),
        "wilcoxon_p": p_val,
    }


def repeated_measures_2x2_anova(
    neither: Sequence[float] | np.ndarray,
    emg_only: Sequence[float] | np.ndarray,
    pose_only: Sequence[float] | np.ndarray,
    both: Sequence[float] | np.ndarray,
) -> dict[str, dict[str, float]]:
    """Exact 2x2 within-subjects RM-ANOVA over N independent users.

    Factors:
    - Factor A (sEMG bottleneck): off (``neither``, ``pose_only``) vs on (``emg_only``, ``both``)
    - Factor B (Pose bottleneck): off (``neither``, ``emg_only``) vs on (``pose_only``, ``both``)
    - Interaction A x B: whether combining both bottlenecks differs from additive effects.
    """
    Y = np.column_stack(
        [
            np.asarray(neither, dtype=np.float64),
            np.asarray(emg_only, dtype=np.float64),
            np.asarray(pose_only, dtype=np.float64),
            np.asarray(both, dtype=np.float64),
        ]
    )
    Y = Y[~np.isnan(Y).any(axis=1)]
    n = Y.shape[0]
    if n < 3:
        raise ValueError(f"Need >= 3 complete users for 2x2 RM-ANOVA, got {n}")

    # Contrast vectors per subject for 2x2 balanced within-subject effects
    c_emg = 0.5 * ((Y[:, 1] + Y[:, 3]) - (Y[:, 0] + Y[:, 2]))
    c_pose = 0.5 * ((Y[:, 2] + Y[:, 3]) - (Y[:, 0] + Y[:, 1]))
    c_int = (Y[:, 3] - Y[:, 2]) - (Y[:, 1] - Y[:, 0])

    out: dict[str, dict[str, float]] = {}
    for name, c in (("emg_bottleneck", c_emg), ("pose_bottleneck", c_pose), ("interaction", c_int)):
        mean_c = float(c.mean())
        ss_eff = n * (mean_c**2)
        ss_err = float(np.sum((c - mean_c) ** 2))
        df1, df2 = 1, n - 1
        ms_err = ss_err / df2
        if ms_err > 1e-15:
            F = float(ss_eff / ms_err)
            p = float(stats.f.sf(F, df1, df2))
        elif ss_eff > 1e-15:
            F = float("inf")
            p = 0.0
        else:
            F = 0.0
            p = 1.0
        eta_p2 = float(ss_eff / (ss_eff + ss_err)) if (ss_eff + ss_err) > 1e-15 else 0.0
        out[name] = {"F": F, "p": p, "partial_eta2": eta_p2, "df1": df1, "df2": df2}
    return out


# ── Zero-Leakage Cross-User Calibration Splits ────────────────────────────────
def make_user_calibration_splits(
    shard: dict[str, np.ndarray],
    protocol: str = "user_to_user_stage",
    budgets_s: Sequence[float] = (0, 5, 10, 30, 60, 120, 300),
    fs: int = 50,
    exclude_idle: bool = True,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Build block-aware, zero-leakage calibration and evaluation frame masks for one held-out user.

    Protocols:
    - ``'user_to_user_stage'``: calibrate from seen-stage recordings (``generalization == 'user'``)
      ordered by block, and evaluate on ALL valid frames of the 6 unseen stages
      (``generalization == 'user_stage'``).
    - ``'cross_session'``: calibrate from the user's earliest session(s) and evaluate on their
      chronologically final session.

    Because simultaneous left/right blocks are never split across calibration and evaluation,
    eval_mask is strictly disjoint from every calibration budget and identical across budgets.
    """
    rec = shard["rec"]
    valid = shard["pose_valid"].astype(bool)
    gen = shard["generalization"].astype(str)
    stage = shard["stage"].astype(str)
    session = shard["session"].astype(str)
    bkey = shard["block_key"].astype(str) if "block_key" in shard else block_key_of_filename(shard["filename"])

    n_recs = len(shard["filename"])
    rec_ok = np.ones(n_recs, dtype=bool)
    if exclude_idle:
        rec_ok &= stage != "unconstrained"

    if protocol == "user_to_user_stage":
        pool_recs = np.where(rec_ok & (gen == "user"))[0]
        eval_recs = np.where(rec_ok & (gen == "user_stage"))[0]
    elif protocol == "cross_session":
        sessions = sorted(np.unique(session[rec_ok]))
        if len(sessions) < 2:
            raise ValueError("cross_session protocol requires at least 2 sessions")
        eval_sess = sessions[-1]
        pool_recs = np.where(rec_ok & (session != eval_sess))[0]
        eval_recs = np.where(rec_ok & (session == eval_sess))[0]
    else:
        raise ValueError(f"Unknown calibration protocol: {protocol!r}")

    # Guarantee zero shared block keys between pool and eval
    eval_blocks = set(bkey[eval_recs])
    pool_recs = np.array([r for r in pool_recs if bkey[r] not in eval_blocks], dtype=np.int32)

    eval_mask = np.isin(rec, eval_recs) & valid
    # Order calibration frames deterministically by recording index (chronological within session)
    pool_idx = np.where(np.isin(rec, pool_recs) & valid)[0]

    splits: list[tuple[float, np.ndarray, np.ndarray]] = []
    for sec in budgets_s:
        n_frames = int(round(float(sec) * fs))
        cal_mask = np.zeros(len(rec), dtype=bool)
        if n_frames > 0 and len(pool_idx) > 0:
            cal_mask[pool_idx[: min(n_frames, len(pool_idx))]] = True
        splits.append((float(sec), cal_mask, eval_mask))
    return splits


def calibration_auc(budgets_s: Sequence[float], errors: Sequence[float]) -> float:
    """Normalized trapezoidal Area Under the Calibration Curve (mean error over budget span)."""
    b = np.asarray(budgets_s, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    span = float(b[-1] - b[0])
    if span <= 0:
        return float(e.mean())
    trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trap(e, b) / span)


# ── Hardware Diagnostics & Persistent Result Saving ───────────────────────────
def print_hardware_report(drive_root: str | Path | None = None) -> dict[str, Any]:
    """Print CPU, RAM, disk, and GPU diagnostics for Colab Pro monitoring."""
    info: dict[str, Any] = {"cpu_count": os.cpu_count()}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            mem = {}
            for line in f:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0]) / (1024**2)
        info["ram_total_gb"] = round(mem.get("MemTotal", 0.0), 1)
        info["ram_avail_gb"] = round(mem.get("MemAvailable", 0.0), 1)
    except OSError:
        pass

    du = shutil.disk_usage(".")
    info["local_disk_free_gb"] = round(du.free / (1024**3), 1)

    if drive_root is not None and Path(drive_root).exists():
        ddu = shutil.disk_usage(drive_root)
        info["drive_free_gb"] = round(ddu.free / (1024**3), 1)

    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 1)
    except ImportError:
        info["cuda_available"] = False

    print("=== Hardware Report ===")
    for k, v in info.items():
        print(f"  {k:20s}: {v}")
    return info


def save_stage_results(
    stage_name: str,
    payload: dict[str, Any],
    drive_root: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> list[Path]:
    """Save structured JSON results to both Google Drive and ``notebooks/big_data/results/``."""
    saved: list[Path] = []
    targets: list[Path] = []
    if drive_root is not None:
        targets.append(Path(drive_root) / "results" / f"{stage_name}.json")
    if repo_root is not None:
        targets.append(Path(repo_root) / "notebooks" / "big_data" / "results" / f"{stage_name}.json")

    serialized = json.dumps(payload, indent=2, sort_keys=False)
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(serialized, encoding="utf-8")
        tmp.replace(p)
        saved.append(p)
    return saved


def load_all_stage_results(
    drive_root: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load all ``stage*.json`` result files (Drive overrides repo if newer/present)."""
    merged: dict[str, dict[str, Any]] = {}
    search_dirs: list[Path] = []
    if repo_root is not None:
        search_dirs.append(Path(repo_root) / "notebooks" / "big_data" / "results")
    if drive_root is not None:
        search_dirs.append(Path(drive_root) / "results")
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("stage*.json")):
            merged[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return merged
