"""Detectors over reference vs current arrays (PR-R1); no function here takes labels (PR-R2)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import ks_2samp

#: Floor on bin mass so an empty bin does not make the PSI log blow up.
EPS = 1e-4


def _check_2d(ref: np.ndarray, cur: np.ndarray) -> None:
    if ref.ndim != 2 or cur.ndim != 2 or ref.shape[1] != cur.shape[1]:
        raise ValueError(f"ref and cur must be [n, K] with equal K, got {ref.shape}, {cur.shape}")
    if ref.shape[0] == 0 or cur.shape[0] == 0:
        raise ValueError("ref and cur must both be non-empty")


def _psi_col(r: np.ndarray, c: np.ndarray, q: np.ndarray) -> float:
    cuts = np.unique(np.quantile(r, q))
    # Bins are (a, b], cut at every distinct reference quantile but the maximum, so a
    # constant or binary column still gets a cut at its value and anything larger lands
    # in a bin the reference never occupied. No cut is nudged with nextafter: snapml
    # sets flush-to-zero for the process, and a subnormal cut above 0.0 collapses onto it.
    inner = cuts[:-1] if cuts.size > 1 else cuts
    rc = np.bincount(np.digitize(r, inner, right=True), minlength=inner.size + 1)
    cc = np.bincount(np.digitize(c, inner, right=True), minlength=inner.size + 1)
    rf, cf = np.clip(rc / r.shape[0], EPS, None), np.clip(cc / c.shape[0], EPS, None)
    return float(np.sum((cf - rf) * np.log(cf / rf)))


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> np.ndarray:
    """Population stability index per column, with bins cut at reference quantiles."""
    _check_2d(ref, cur)
    q = np.linspace(0.0, 1.0, bins + 1)
    # Columns are independent and numpy drops the GIL, so threads cut wall time (#113). The
    # pool is made here, by the calling thread, so its workers inherit snapml's flush-to-zero.
    with ThreadPoolExecutor() as pool:
        cols = pool.map(lambda k: _psi_col(ref[:, k], cur[:, k], q), range(ref.shape[1]))
        return np.array(list(cols), dtype=np.float64)


def ks_frac(ref: np.ndarray, cur: np.ndarray, alpha: float = 0.01) -> float:
    """Fraction of columns whose two-sample KS test rejects at ``alpha``."""
    _check_2d(ref, cur)
    with ThreadPoolExecutor() as pool:  # as in psi (#113)
        p = np.array(
            list(pool.map(lambda k: ks_2samp(ref[:, k], cur[:, k]).pvalue, range(ref.shape[1])))
        )
    return float((p < alpha).mean())


def conf_shift(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    """KS statistic between reference and current model scores."""
    if ref_p.size == 0 or cur_p.size == 0:
        raise ValueError("ref_p and cur_p must both be non-empty")
    return float(ks_2samp(ref_p, cur_p).statistic)


def alert_shift(ref_p: np.ndarray, cur_p: np.ndarray, threshold: float) -> float:
    """|log ratio| of the share of scores at or above the validation threshold (PR-R1)."""
    if ref_p.size == 0 or cur_p.size == 0:
        raise ValueError("ref_p and cur_p must both be non-empty")
    ref_rate = (ref_p >= threshold).mean()
    cur_rate = (cur_p >= threshold).mean()
    return float(abs(np.log(cur_rate + EPS) - np.log(ref_rate + EPS)))
