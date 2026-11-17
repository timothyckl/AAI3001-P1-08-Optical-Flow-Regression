"""Run the verified CPU ONNX exports with state local to each video."""

from pathlib import Path
from typing import Literal

import numpy as np

from .onnx.Inference import SpeedPredictor


Model = Literal["cnn", "gru", "transformer"]
MODEL_NAMES = {"cnn": "CNN", "gru": "CNN-GRU", "transformer": "CNN-Transformer"}
FLOW_WINDOWS = {"cnn": 9, "gru": 15, "transformer": 15}
MODELS = Path(__file__).resolve().parent / "onnx"


class Predictor:
    def __init__(self, name: Model) -> None:
        self.predictor = SpeedPredictor(MODEL_NAMES[name], MODELS)

    def predict(self, flow: np.ndarray) -> float:
        return self.predictor.predict(flow)
