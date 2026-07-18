"""ADGNN: adaptive dynamic GNN for inductive link prediction."""

from .data import InductiveDataset
from .model import ADGNN

__all__ = ["ADGNN", "InductiveDataset"]
