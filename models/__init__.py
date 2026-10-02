"""Dashcam speed estimators and their shared optical-flow encoder."""

from .baseline import Baseline
from .flowcnn import FlowCNN
from .flowencoder import FlowEncoder
from .flowgru import FlowGRU
from .flowtransformer import FlowTransformer

MODEL_CLASSES = {
    "baseline": Baseline,
    "cnn": FlowCNN,
    "gru": FlowGRU,
    "transformer": FlowTransformer,
}

__all__ = ["Baseline", "FlowCNN", "FlowEncoder", "FlowGRU", "FlowTransformer", "MODEL_CLASSES"]
