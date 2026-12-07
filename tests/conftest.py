from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from t2p.data import CanonicalData, load_canonical
from t2p.synth import SynthConfig, SyntheticDataset, generate

SMALL = SynthConfig(n_subjects=6, days=14, seed=7)


@dataclass
class Workspace:
    root: Path
    data_dir: Path
    models_dir: Path
    synth: SyntheticDataset
    data: CanonicalData
    train_results: dict


@pytest.fixture(scope="session")
def small_synth() -> SyntheticDataset:
    return generate(SMALL)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory, small_synth: SyntheticDataset) -> Workspace:
    from t2p.ml.pipeline import train
    from t2p.synth.photos import write_demo_photos

    root = tmp_path_factory.mktemp("ws")
    data_dir = root / "synthetic"
    small_synth.save(str(data_dir))
    write_demo_photos(data_dir / "photos", n=3, seed=1)
    data = load_canonical(data_dir)
    res = train(data, root / "models")
    return Workspace(root, data_dir, root / "models", small_synth, data, res)
