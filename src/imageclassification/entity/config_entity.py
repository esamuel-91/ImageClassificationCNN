from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_URL: str
    local_data_path: Path
    unzip_dir: Path
    splitted_dir: Path

@dataclass(frozen=True)
class PrepareBaseModelConfig:
    root_dir: Path
    base_model_path: Path
    updated_base_model_path: Path
    image_shape: list
    weights: str
    classes:int
    freeze_all: bool
    freeze_till: int
    include_top: bool
    learning_rate: float

@dataclass(frozen=True)
class TrainerConfig:
    root_dir: Path
    updated_base_model_path: Path
    model_path: Path
    train_path: Path
    val_path: Path
    epochs: int
    batch_size: int
    learning_rate: float
    TRAINER_PARAMS: dict

@dataclass(frozen=True)
class EvaluationConfig:
    root_dir: Path
    model_path: Path
    test_path: Path
    scores: Path
    EVALUATION_PARAMS: dict