from src.imageclassification.config.configuration import ConfigurationManager
from src.imageclassification.components.evaluation import Evaluation

class EvaluationTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        evaluation_config = config.get_evaluation_config()
        evaluation = Evaluation(
            config=evaluation_config
        )

        evaluation.initiate_evaluation()