"""Model settings shared by the experiment runners."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    steps: int
    batch_size: int
    epochs: int | None = None
    seed: int = 0
    crop: bool = True
    flow_window: int = 15
    augmentation: bool = True
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    model_args: tuple[tuple[str, int | bool], ...] = ()

# default configs
cnn_config = Config(steps=1, batch_size=64)
gru_config = Config(steps=40, batch_size=16)
transformer_config = Config(steps=40, batch_size=16)

configs = {
    "cnn": cnn_config,
    "gru": gru_config,
    "transformer": transformer_config,
}
