import numpy as np
import pandas as pd

from t2p.core.constants import GRID_MINUTES, HORIZON_STEPS
from t2p.ml.splits import EMBARGO_STEPS, chronological_split


def _meta(n_subjects=3, n=2000):
    rows = []
    for s in range(n_subjects):
        ts = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
        rows.append(pd.DataFrame({"subject_id": f"S{s}", "ts": ts}))
    return pd.concat(rows, ignore_index=True)


def test_order_and_embargo():
    meta = _meta()
    labels = chronological_split(meta)
    step = pd.Timedelta(minutes=GRID_MINUTES)
    for _, g in meta.assign(label=labels).groupby("subject_id"):
        spans = {k: (v["ts"].min(), v["ts"].max()) for k, v in g.groupby("label") if k != "gap"}
        assert set(spans) == {"train", "val", "cal", "test"}
        # Targets of the last train anchor end before the embargo-protected val start.
        assert spans["train"][1] + HORIZON_STEPS * step < spans["val"][0]
        assert spans["val"][0] - spans["train"][1] >= (EMBARGO_STEPS + HORIZON_STEPS) * step
        assert spans["val"][1] + HORIZON_STEPS * step < spans["cal"][0]
        assert spans["cal"][1] + HORIZON_STEPS * step <= spans["test"][0]
        assert spans["test"][0] - spans["cal"][1] >= EMBARGO_STEPS * step


def test_target_windows_never_overlap_between_sets():
    meta = _meta(1, 1500)
    labels = chronological_split(meta)
    owner = {}
    for i, lab in enumerate(labels):
        if lab == "gap":
            continue
        for h in range(HORIZON_STEPS + 1):
            assert owner.setdefault(i + h, lab) == lab


def test_every_row_labelled():
    labels = chronological_split(_meta())
    assert set(np.unique(labels)) <= {"train", "val", "cal", "test", "gap"}
