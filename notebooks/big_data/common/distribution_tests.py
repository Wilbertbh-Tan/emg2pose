"""Distribution tests for EMG envelopes, joint angles and PCA scores (issue #5).

One-sample tests per unit (user, stage, or pooled): Lilliefors normality, Hartigan's dip
(multimodality), Gaussian-mixture BIC mode count, and a largest-gap statistic against a normal
null. Two-sample KS compares the same stage and hand across sessions of one user (within) and
across users (between). Run ``python distribution_tests.py`` for the self-tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

THIN: int = 25  # 0.5 s at 50 Hz; envelope frames closer than this are strongly autocorrelated
MIN_N: int = 30
MAX_N: int = 1000


def thin_index(rec: np.ndarray, mask: np.ndarray | None = None, step: int = THIN) -> np.ndarray:
    """Indices of every ``step``-th frame within each recording, restricted to ``mask``."""
    ok = np.ones(len(rec), bool) if mask is None else mask
    parts = [np.where((rec == r) & ok)[0][::step] for r in np.unique(rec[ok])]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def lilliefors_test(x: np.ndarray) -> tuple[float, float]:
    """KS distance to a normal with estimated mean/SD, with Lilliefors-corrected p-value."""
    from statsmodels.stats.diagnostic import lilliefors

    d, p = lilliefors(x, dist="norm", pvalmethod="table")
    return float(d), float(p)


def dip_test(x: np.ndarray) -> tuple[float, float]:
    """Hartigan's dip statistic and p-value (null: unimodal)."""
    import diptest

    dip, p = diptest.diptest(np.asarray(x, float))
    return float(dip), float(p)


def gmm_best_k(x: np.ndarray, k_max: int = 4, seed: int = 0) -> int:
    """Number of 1-D Gaussian components (1..k_max) with the lowest BIC."""
    from sklearn.mixture import GaussianMixture

    x = np.asarray(x, float).reshape(-1, 1)
    bics = [GaussianMixture(k, random_state=seed).fit(x).bic(x) for k in range(1, k_max + 1)]
    return int(np.argmin(bics)) + 1


def max_gap(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> float:
    """Largest spacing between sorted values inside the [lo, hi] percentile range, divided by the IQR."""
    x = np.sort(np.asarray(x, float))
    a, b = np.percentile(x, [lo, hi])
    iqr = float(np.subtract(*np.percentile(x, [75, 25])))
    core = x[(x >= a) & (x <= b)]
    if len(core) < 3 or iqr <= 0:
        return float("nan")
    return float(np.diff(core).max() / iqr)


def gap_test(x: np.ndarray, n_null: int = 100, rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Observed max gap and its p-value against normal samples with the same mean, SD and n."""
    rng = rng or np.random.default_rng(0)
    obs = max_gap(x)
    null = np.array([max_gap(rng.normal(x.mean(), x.std(), size=len(x))) for _ in range(n_null)])
    return obs, float((1 + np.sum(null >= obs)) / (n_null + 1))


_KEYS = ("skew", "kurtosis", "lillie_D", "lillie_p", "dip", "dip_p", "gmm_k", "max_gap_iqr", "gap_p")


def describe_sample(x: np.ndarray, max_n: int = MAX_N, n_null: int = 100, seed: int = 0) -> dict[str, float]:
    """All one-sample tests on a random subsample of at most ``max_n`` finite values."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) > max_n:
        x = rng.choice(x, max_n, replace=False)
    if len(x) < MIN_N or np.ptp(x) == 0:
        return {"n": len(x), **{k: float("nan") for k in _KEYS}}
    d, p_l = lilliefors_test(x)
    dip, p_dip = dip_test(x)
    gap, p_gap = gap_test(x, n_null=n_null, rng=rng)
    return {
        "n": len(x),
        "skew": float(stats.skew(x)),
        "kurtosis": float(stats.kurtosis(x)),
        "lillie_D": d,
        "lillie_p": p_l,
        "dip": dip,
        "dip_p": p_dip,
        "gmm_k": gmm_best_k(x, seed=seed),
        "max_gap_iqr": gap,
        "gap_p": p_gap,
    }


def test_table(
    X: np.ndarray,
    names: list[str],
    unit_ids: np.ndarray,
    unit_col: str,
    max_n: int = MAX_N,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per (unit, feature) with all one-sample tests and BH-corrected q-values."""
    rows = []
    for u in np.unique(unit_ids):
        m = unit_ids == u
        for c, name in enumerate(names):
            row = describe_sample(X[m, c], max_n=max_n, seed=seed)
            row.update({unit_col: u, "feature": name})
            rows.append(row)
    df = pd.DataFrame(rows)
    for col in ("lillie_p", "dip_p", "gap_p"):
        ok = df[col].notna()
        df[col.replace("_p", "_q")] = np.nan
        if ok.any():
            df.loc[ok, col.replace("_p", "_q")] = stats.false_discovery_control(df.loc[ok, col].to_numpy())
    return df


def summarize(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Per feature: share of units that reject normality / unimodality / no-gap, and typical effect sizes."""
    return df.groupby("feature").agg(
        n_units=("n", "size"),
        non_normal=("lillie_q", lambda q: float((q < alpha).mean())),
        multimodal=("dip_q", lambda q: float((q < alpha).mean())),
        gappy=("gap_q", lambda q: float((q < alpha).mean())),
        median_lillie_D=("lillie_D", "median"),
        median_gmm_k=("gmm_k", "median"),
        median_skew=("skew", "median"),
    )


def within_between_ks(
    X: np.ndarray,
    user: np.ndarray,
    session: np.ndarray,
    side: np.ndarray,
    stage: np.ndarray,
    names: list[str],
    min_n: int = MIN_N,
    max_pairs: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Two-sample KS D for the same stage and hand: two sessions of one user vs two different users."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in np.unique(stage):
        idx_s = np.where(stage == s)[0]
        groups: dict[tuple[str, str, str], np.ndarray] = {}
        for i in idx_s:
            groups.setdefault((user[i], session[i], side[i]), []).append(i)
        groups = {k: np.asarray(v) for k, v in groups.items() if len(v) >= min_n}
        keys = sorted(groups)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if a[2] == b[2]]
        by_kind = {
            "within_user": [p for p in pairs if p[0][0] == p[1][0]],
            "between_user": [p for p in pairs if p[0][0] != p[1][0]],
        }
        for kind, pp in by_kind.items():
            if len(pp) > max_pairs:
                pp = [pp[i] for i in rng.choice(len(pp), max_pairs, replace=False)]
            for a, b in pp:
                for c, name in enumerate(names):
                    d = stats.ks_2samp(X[groups[a], c], X[groups[b], c]).statistic
                    rows.append({"stage": s, "feature": name, "kind": kind,
                                 "user_a": a[0], "user_b": b[0], "D": float(d)})
    return pd.DataFrame(rows)


def per_user_shift(wb: pd.DataFrame) -> pd.DataFrame:
    """Mean KS D per user for within- and between-user pairs (each between pair counts for both users)."""
    long = pd.concat([
        wb.rename(columns={"user_a": "user"}).drop(columns="user_b"),
        wb.rename(columns={"user_b": "user"}).drop(columns="user_a"),
    ])
    return long.groupby(["user", "kind"])["D"].mean().unstack()


def bootstrap_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI over units."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    boots = np.random.default_rng(seed).choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def pca_fit(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean (D,), top-k components (k, D) and their explained-variance ratios."""
    mu = X.mean(axis=0)
    _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
    var = s ** 2
    return mu, vt[:k], var[:k] / var.sum()


def _self_test() -> None:
    rng = np.random.default_rng(0)
    normal = describe_sample(rng.normal(size=1000), seed=1)
    bimodal = describe_sample(np.r_[rng.normal(-3, 0.5, 500), rng.normal(3, 0.5, 500)], seed=1)
    skewed = describe_sample(rng.exponential(size=1000), seed=1)
    assert normal["dip_p"] > 0.05 and normal["gmm_k"] == 1, normal
    assert bimodal["dip_p"] < 0.01 and bimodal["gmm_k"] >= 2 and bimodal["gap_p"] < 0.05, bimodal
    assert skewed["lillie_p"] < 0.001, skewed
    assert list(thin_index(np.repeat([0, 1], 100), step=25)) == [0, 25, 50, 75, 100, 125, 150, 175]
    print("distribution_tests self-tests passed")


if __name__ == "__main__":
    _self_test()
