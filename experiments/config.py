from dataclasses import dataclass
from typing import Tuple
import torch

@dataclass
class DataConfig:
    data_dir: str = "../data/raw"
    img_size: Tuple[int, int] = (224, 224)
    batch_size: int = 16
    val_split: float = 0.2
    seed: int = 42
    num_workers: int = 2

@dataclass
class AugmentationConfig:
    h_flip: float = 0.5
    brightness: float = 0.2
    contrast: float = 0.2

@dataclass
class ModelConfig:
    name: str = "efficientnet_b0"
    num_classes: int = 4  # penguin, pigeon, ostrich, other
    unfreeze_epoch: int = 100  # Не размораживаем
    dropout_rate: float = 0.6   # Увеличиваем dropout

@dataclass
class TrainingConfig:
    lr: float = 0.00001
    epochs: int = 30
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    weight_decay: float = 0.01
    label_smoothing: float = 0.2

@dataclass
class ExperimentConfig:
    data: DataConfig
    augment: AugmentationConfig
    model: ModelConfig
    training: TrainingConfig
