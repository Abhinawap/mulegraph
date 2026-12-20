"""Per-batch scores and lead time (PR-R3, PR-R4); labels enter only through the F1 curve."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd
import scipy

from mulegraph.config import DetectorConfig
from mulegraph.drift.detectors import alert_shift, conf_shift, ks_frac, psi
from mulegraph.util import hash_arrays, hash_files, write_json


class Detector(NamedTuple):
    """One detector: its scorer, its DetectorConfig flag field and plain words (PR-R1)."""

    #: ``(ref_x, cur_x, ref_p, cur_p, cfg, threshold)`` to one number that rises with drift.
    score: Callable[..., float]
    flag: str
    compares: str
    means: str


#: Read-only, so a run cannot swap a scorer in place for the test's recompute to inherit (PR-R2).
DETECTORS = MappingProxyType(
    {
        "psi": Detector(
            lambda rx, cx, rp, cp, c, t: float(psi(rx, cx, c.bins).max()),
            "psi_flag",
            "input features",
            "the largest shift of any one feature",
        ),
        "ks": Detector(
            lambda rx, cx, rp, cp, c, t: ks_frac(rx, cx, c.ks_alpha),
            "ks_frac",
            "input features",
            "the share of features whose distribution differs",
        ),
        "conf": Detector(
            lambda rx, cx, rp, cp, c, t: conf_shift(rp, cp),
            "conf_flag",
            "model scores",
            "how far the score distribution has moved",
        ),
        "alert": Detector(
            lambda rx, cx, rp, cp, c, t: alert_shift(rp, cp, t),
            "alert_flag",
            "model scores",
            "how much the share of alerts has changed",
        ),
    }
)


def _flush_to_zero() -> bool:
    """Whether snapml's flush-to-zero is on; only runs that build features import it (#113)."""
    return bool(np.float64(5e-324) + 0.0 == 0.0)


def _calibrated(
    values: np.ndarray,
    proba: np.ndarray,
    batch: np.ndarray,
    ref_batches: np.ndarray,
    cfg: DetectorConfig,
    threshold: float,
    cache: Path | None,
) -> dict[str, float]:
    """Each detector's largest leave-one-out score inside the reference (PR-R2, #113)."""
    ref = np.isin(batch, ref_batches)
    present = [b for b in ref_batches if (batch == b).any()]
    if len(present) < 2:
        raise ValueError("calibrate needs at least two populated reference batches")
    path = None
    if cache is not None:
        # Keyed by everything the levels are computed from, detector code included, so a
        # changed input or scorer can never be served levels from before the change.
        key = hash_arrays(
            {"values": values[ref], "proba": proba[ref], "batch": batch[ref]},
            extra={
                "cfg": cfg.model_dump(),
                "threshold": threshold,
                "code": hash_files([Path(__file__), Path(__file__).with_name("detectors.py")]),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "flush_to_zero": _flush_to_zero(),
            },
        )
        path = cache / f"{key}.json"
        if path.is_file():
            return json.loads(path.read_text())
    scores: dict[str, list[float]] = {name: [] for name in cfg.detectors}
    for b in present:
        # One leave-one-out slice per batch, shared by every detector.
        rest, cur = ref & (batch != b), batch == b
        rx, cx, rp, cp = values[rest], values[cur], proba[rest], proba[cur]
        for name in cfg.detectors:
            scores[name].append(DETECTORS[name].score(rx, cx, rp, cp, cfg, threshold))
    levels = {name: max(s) for name, s in scores.items()}
    if path is not None:
        write_json(path, levels)  # a torn write loses its closing brace and fails to load
    return levels


def score_batches(
    values: np.ndarray,
    proba: np.ndarray,
    batch: np.ndarray,
    ref_batches: Sequence[int],
    cfg: DetectorConfig,
    *,
    threshold: float,
    cache: Path | None = None,
) -> pd.DataFrame:
    """Score every non-reference batch against the reference batches; rows are all units.

    With ``cfg.calibrate`` the threshold is each detector's largest leave-one-out score inside
    the reference window, so a batch is flagged only when it differs from the reference more
    than the reference batches differ from each other; ``cache`` keeps those levels on disk.
    Labels are never seen (PR-R2).
    """
    ref_batches = np.asarray(ref_batches)
    ref = np.isin(batch, ref_batches)
    if not ref.any():
        raise ValueError(f"no rows fall in the reference batches {ref_batches.tolist()}")
    detectors = {name: DETECTORS[name] for name in cfg.detectors}
    thresholds = {name: getattr(cfg, d.flag) for name, d in detectors.items()}
    if cfg.calibrate:
        thresholds.update(_calibrated(values, proba, batch, ref_batches, cfg, threshold, cache))
    rx, rp = values[ref], proba[ref]
    rows = []
    for b in np.unique(batch[~ref]):
        cur = batch == b
        for name, d in detectors.items():
            s = d.score(rx, values[cur], rp, proba[cur], cfg, threshold)
            rows.append((name, int(b), s, s > thresholds[name], thresholds[name]))
    return pd.DataFrame(rows, columns=["detector", "batch_id", "score", "flagged", "threshold"])


def _first_run(times: np.ndarray, hits: np.ndarray, run: int) -> float:
    """First time that starts ``run`` consecutive hits, or NaN."""
    for i in range(len(hits) - run + 1):
        if hits[i : i + run].all():
            return float(times[i])
    return float("nan")


def lead_time(
    curve: pd.DataFrame,
    scores: pd.DataFrame,
    ref_f1: float,
    drop: float,
    drop_run: int,
) -> pd.DataFrame:
    """Per detector: first ``drop_run``-long F1 fall − first ``drop_run``-long flag run (PR-R4)."""
    level = (1.0 - drop) * ref_f1
    ordered = curve.sort_values("time")
    first_drop = _first_run(
        ordered["time"].to_numpy(), (ordered["f1"] < level).to_numpy(), drop_run
    )
    rows = []
    for detector, block in scores.groupby("detector", sort=False):
        block = block.sort_values("batch_id")
        first_flag = _first_run(block["batch_id"].to_numpy(), block["flagged"].to_numpy(), drop_run)
        rows.append(
            {
                "detector": detector,
                "first_flag": first_flag,
                "first_drop": first_drop,
                "lead": first_drop - first_flag,
                "drop_level": level,
            }
        )
    return pd.DataFrame(
        rows, columns=["detector", "first_flag", "first_drop", "lead", "drop_level"]
    )
