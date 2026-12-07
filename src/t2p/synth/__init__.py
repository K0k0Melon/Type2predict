"""Seeded synthetic T2D data: CGM, logged meals (+ photos), activity, medications."""

from t2p.synth.generator import SynthConfig, SyntheticDataset, generate

__all__ = ["SynthConfig", "SyntheticDataset", "generate"]
