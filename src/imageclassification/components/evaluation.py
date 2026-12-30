from src.imageclassification.config.configuration import EvaluationConfig
from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger
import mlflow
import traceback
import tensorflow as tf
from src.imageclassification.utils.common import save_json

import sys


class Evaluation:
    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    def get_trained_model(self):
        """
        Fetches the trained model from the artifacts folder and returns it
        """
        try:
            logger.info(f"Loading the trained model...")
            self.model = tf.keras.models.load_model(filepath=self.config.model_path)

            return self.model
        except Exception as e:
            logger.exception("Exception occured while getting the trained model.")
            raise ImageClassificationException(e, sys) from e

    def _val_generator(self):
        datagenerator_kwargs = dict(
            preprocessing_function=tf.keras.applications.resnet50.preprocess_input,
            validation_split=0.20,
        )

        dataflow_kwargs = dict(
            target_size=self.config.EVALUATION_PARAMS.image_shape[:-1],
            batch_size=self.config.EVALUATION_PARAMS.batch_size,
            interpolation=self.config.EVALUATION_PARAMS.interpolation,
            class_mode = self.config.EVALUATION_PARAMS.class_mode
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.test_path,
            subset="validation",
            shuffle=False,
            **dataflow_kwargs,
        )

        return self.valid_generator

    def initiate_evaluation(self):
        """
        Evaluate the model on test data and saves the scores in json file.
        """
        with mlflow.start_run(nested=True, run_name="Evaluating Model"):
            try:
                logger.info("Preprocessing the images using datagenerator...")
                valid_generator = self._val_generator()
                logger.info(f"Loading the train model...")
                self.model = self.get_trained_model()

                logger.info(f"Evaluating the model..")
                self.score = self.model.evaluate(valid_generator)

                scores = {
                    "loss": self.score[0],
                    "accuracy": self.score[1],
                    "auc": self.score[2],
                }

                logger.info(f"Saving the scores into the artifacts folder...")
                self.config.scores.parent.mkdir(parents=True, exist_ok=True)
                save_json(self.config.scores, scores)
                mlflow.log_metrics(scores)

            except Exception as e:
                mlflow.log_text(
                    traceback.format_exc(), "evaluation_error_traceback.txt"
                )
                logger.exception("Exception occured while evaluating the model.")
                raise ImageClassificationException(e, sys) from e
