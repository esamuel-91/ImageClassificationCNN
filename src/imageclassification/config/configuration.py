
from src.imageclassification.entity.config_entity import *
from src.imageclassification.constants import *
from pathlib import Path
from src.imageclassification.utils.common import (
    read_yaml,
    create_directories
)


class ConfigurationManager:

    def __init__(
        self,
        config_file_path=CONFIG_FILE_PATH,
        params_file_path=PARAMS_FILE_PATH
    ) -> None:

        self.config = read_yaml(config_file_path)
        self.params = read_yaml(params_file_path)

        create_directories([self.config.artifacts_root])

    def get_ingestion_config(self) -> DataIngestionConfig:

        config = self.config.data_ingestion

        create_directories([config.root_dir])

        ingestion_config = DataIngestionConfig(
            root_dir=Path(config.root_dir),
            source_URL=config.source_URL,
            local_data_path=Path(config.local_data_path),
            unzip_dir=Path(config.unzip_dir),
            splitted_dir=Path(config.splitted_dir)
        )

        return ingestion_config

    def get_base_model_config(self) -> PrepareBaseModelConfig:

        config = self.config.prepare_base_model
        params = self.params

        create_directories([config.root_dir])

        base_model_config = PrepareBaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=Path(config.base_model_path),
            updated_base_model_path=Path(config.updated_base_model_path),
            image_shape=params.image_shape,
            weights=params.weights,
            classes=params.classes,
            freeze_all=params.freeze_all,
            freeze_till=params.freeze_till,
            include_top=params.include_top,
            learning_rate=params.learning_rate,
        )

        return base_model_config

    def get_trainer_config(self) -> TrainerConfig:

        config = self.config.trainer
        params = self.params

        create_directories([config.root_dir])

        trainer_config = TrainerConfig(
            root_dir=Path(config.root_dir),
            updated_base_model_path=Path(config.updated_base_model_path),
            model_path=Path(config.model_path),
            train_path=Path(config.train_path),
            val_path=Path(config.val_path),
            epochs=params.epochs,
            batch_size=params.batch_size,
            learning_rate=params.learning_rate,
            TRAINER_PARAMS=params,
        )

        return trainer_config

    def get_evaluation_config(self) -> EvaluationConfig:

        config = self.config.evaluation
        params = self.params

        create_directories([config.root_dir])

        evaluation_config = EvaluationConfig(
            root_dir=Path(config.root_dir),
            model_path=Path(config.model_path),
            test_path=Path(config.test_path),
            scores=Path(config.scores),
            EVALUATION_PARAMS=params
        )

        return evaluation_config
