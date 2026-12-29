from src.imageclassification.config.configuration import ConfigurationManager
from src.imageclassification.components.trainer import ModelTrainer

class TrainerTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        trainer_config = config.get_trainer_config()
        trainer = ModelTrainer(
            config=trainer_config
        )

        trainer.initiate_training()