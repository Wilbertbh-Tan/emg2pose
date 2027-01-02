"""Pose-gap analysis and imputation benchmark for emg2pose shards."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from s3_streaming import FS_OUT, IMPUTE_METHODS, impute_gaps, runs


def gap_table(valid: np.ndarray, rec: np.ndarray, rec_meta: dict[str, np.ndarray], fs: int = FS_OUT) -> pd.DataFrame:
    """One row per invalid run: recording, start and length (s), position (start / end / interior), plus recording metadata."""
    rows = []
    for r in np.unique(rec):
        v = valid[rec == r]
        n = len(v)
        for a, b in runs(~v):
            rows.append({
                "rec": int(r),
                "start_s": a / fs,
                "len_s": (b - a) / fs,
                "where": "start" if a == 0 else "end" if b == n else "interior",
                "rec_len_s": n / fs,
                **{k: m[r] for k, m in rec_meta.items()},
            })
    return pd.DataFrame(rows)


def benchmark(
    pose: np.ndarray,
    valid: np.ndarray,
    rec: np.ndarray,
    gap_lens_s: tuple[float, ...] = (0.1, 0.2, 0.5, 1.0, 2.0),
    methods: tuple[str, ...] = IMPUTE_METHODS,
    n_gaps: int = 200,
    margin: int = 10,
    seed: int = 0,
    fs: int = FS_OUT,
) -> pd.DataFrame:
    """Cut artificial gaps into valid pose, fill them with each method, and score against the truth."""
    rng = np.random.default_rng(seed)
    bounds = {r: np.where(rec == r)[0] for r in np.unique(rec)}
    rows = []
    for L_s in gap_lens_s:
        L = int(round(L_s * fs))
        cands = [(r, a + margin, b - margin - L)
                 for r, idx in bounds.items() for a, b in runs(valid[idx]) if b - a >= L + 2 * margin]
        for _ in range(n_gaps if cands else 0):
            r, lo, hi = cands[rng.integers(len(cands))]
            s = int(rng.integers(lo, hi + 1))
            P = pose[bounds[r]]
            v = valid[bounds[r]].copy()
            v[s:s + L] = False
            for m in methods:
                filled, _ = impute_gaps(P, v, m, max_gap_s=np.inf, fs=fs)
                d_fill = np.diff(filled[s - 1:s + L + 1], axis=0)
                d_true = np.diff(P[s - 1:s + L + 1], axis=0)
                rows.append({
                    "gap_s": L_s,
                    "method": m,
                    "rec": int(r),
                    "angle_err_deg": float(np.abs(filled[s:s + L] - P[s:s + L]).mean()),
                    "vel_err_deg_s": float(np.abs(d_fill - d_true).mean() * fs),
                    "filled": filled[s:s + L],
                    "true": P[s:s + L],
                })
    return pd.DataFrame(rows)


def filled_vs_true_ks(bench: pd.DataFrame, joint_names: list[str]) -> pd.DataFrame:
    """Per method and joint: two-sample KS D between filled and true values over all benchmark gaps."""
    rows = []
    for m, g in bench.groupby("method"):
        F, T = np.concatenate(g["filled"].to_list()), np.concatenate(g["true"].to_list())
        for j, name in enumerate(joint_names):
            rows.append({"method": m, "joint": name, "ks_D": float(stats.ks_2samp(F[:, j], T[:, j]).statistic)})
    return pd.DataFrame(rows).pivot(index="joint", columns="method", values="ks_D")


def _self_test() -> None:
    t = np.arange(500)
    pose = np.c_[np.sin(t / 20), np.cos(t / 30)].astype(np.float32)
    valid = np.ones(500, bool)
    valid[[0, 1]] = False
    valid[100:110] = False
    valid[300:400] = False
    filled, imp = impute_gaps(pose, valid, "linear", max_gap_s=0.5, fs=50)
    assert imp[100:110].all() and not imp[:2].any() and not imp[300:400].any(), "only short interior gaps are filled"
    assert np.abs(filled[100:110] - pose[100:110]).max() < 0.05
    bench = benchmark(pose, np.ones(500, bool), np.zeros(500, int), gap_lens_s=(0.2,), n_gaps=20)
    err = bench.groupby("method")["angle_err_deg"].mean()
    assert err["linear"] < err["median"], err
    print("imputation self-tests passed")


if __name__ == "__main__":
    _self_test()
