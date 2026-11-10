"""Stream predictions from the repository's pretrained checkpoints."""

from collections import deque
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from models import MODEL_CLASSES, FlowGRU, FlowTransformer


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
Model = Literal["cnn", "gru", "transformer"]
FLOW_WINDOWS = {"cnn": 9, "gru": 15, "transformer": 15}


@cache
def load_model(name: Model) -> nn.Module:
    """Load weights once. Each video run owns its temporal state."""
    arguments = {"hidden": 256} if name == "gru" else {}
    model = MODEL_CLASSES[name](**arguments)
    checkpoint = torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


class Predictor:
    def __init__(self, name: Model) -> None:
        self.model = load_model(name)
        self.state = None
        self.features = deque(
            maxlen=self.model.context_length if isinstance(self.model, FlowTransformer) else 0,
        )

    @torch.inference_mode()
    def predict(self, flow: np.ndarray) -> float:
        field = torch.from_numpy(flow).unsqueeze(0)
        if isinstance(self.model, FlowGRU):
            speeds, self.state = self.model(field.unsqueeze(0), self.state)
            return speeds[0, -1].item()
        if isinstance(self.model, FlowTransformer):
            self.features.append(self.model.encoder(field))
            features = torch.stack(tuple(self.features), dim=1)
            return self.model.predict_features(features)[0, -1].item()
        return self.model(field)[0].item()
