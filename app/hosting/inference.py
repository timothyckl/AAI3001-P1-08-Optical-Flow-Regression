"""Run the verified CPU ONNX exports with state local to each video."""

from pathlib import Path
from typing import Literal

import numpy as np

from .onnx.Inference import SpeedPredictor


Model = Literal["cnn", "gru", "transformer"]
