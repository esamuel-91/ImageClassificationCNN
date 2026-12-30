from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger

import mlflow
import argparse
import importlib
import sys


class TrainingPipeline:
    def __init__(self) -> None:
        self.stages = {
            "data_ingestion": (
                "Data Ingestion Stage",
                "src.imageclassification.pipeline.stage_01_data_ingestion",
                "DataIngestionTrainingPipeline",
            ),
            "prepare_base_model": (
                'Prepare Base Model Stage',
                'src.imageclassification.pipeline.stage_02_prepare_base_model',
                'PrepareBaseModelTrainingPipeline'
            ),
            "trainer": (
                'Trainer Stage',
                'src.imageclassification.pipeline.stage_03_trainer',
                'TrainerTrainingPipeline'
            ),
            'evaluation': (
                'Evaluation Stage',
                'src.imageclassification.pipeline.stage_04_evaluation',
                'EvaluationTrainingPipeline'
            )
        }

    def run_stage(self, stage_name: str):
        if stage_name not in self.stages:
            raise ValueError(f"Invalid stage: {stage_name}")

        stage_title, module_name, class_info = self.stages[stage_name]
        try:
            logger.info(f">>>>> {stage_title} started <<<<<")
            module = importlib.import_module(module_name)
            pipeline_class = getattr(module, class_info)
            pipeline = pipeline_class()
            pipeline.main()
            logger.info(f">>>>> {stage_title} completed <<<<<\nx=========x")
        except Exception as e:
            logger.exception(f"Exception occured while running stage: {stage_name}")
            raise ImageClassificationException(e, sys) from e

    def run_all(self):
        for stage_name in self.stages:
            self.run_stage(stage_name=stage_name)


def main():
    parser = argparse.ArgumentParser(
        description="Image Classification DL Training Pipeline"
    )

    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=[
            "all",
            "data_ingestion",
            "prepare_base_model",
            "trainer",
            "evaluation"
        ],
        help="Specify the stage name to be initialized.",
    )

    args = parser.parse_args()

    mlflow.set_experiment("Image Classification")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")

    with mlflow.start_run(run_name=args.stage):
        try:
            pipeline = TrainingPipeline()
            if args.stage == "all":
                pipeline.run_all()
            else:
                pipeline.run_stage(stage_name=args.stage)
        except Exception as e:
            logger.exception("Training Pipeline Execution Failed")
            raise ImageClassificationException(e, sys) from e


if __name__ == "__main__":
    main()
