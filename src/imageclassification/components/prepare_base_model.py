from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger
from src.imageclassification.config.configuration import PrepareBaseModelConfig
from src.imageclassification.utils.common import save_model
import tensorflow as tf
import mlflow
import traceback
import sys


class PrepareBaseModel:
    def __init__(self, config: PrepareBaseModelConfig) -> None:
        self.config = config

    def get_base_model(self):
        """
        Fetches the base model from keras.applications
        and saves the model into the artifacts folder.
        """
        try:
            self.base_model = tf.keras.applications.resnet50.ResNet50(
                include_top=self.config.include_top,
                weights=self.config.weights,
                input_shape=self.config.image_shape,
            )
            logger.info(f"Saving the base model into the artifacts folder...")
            self.config.base_model_path.parent.mkdir(parents=True, exist_ok=True)
            save_model(path=self.config.base_model_path, model=self.base_model)

            mlflow.log_params(
                {
                    "inclue_top": self.config.include_top,
                    "weights": self.config.weights,
                    "input_shape": self.config.image_shape,
                }
            )

            return self.base_model
        except Exception as e:
            logger.exception("Exception occured while getting the base model.")
            raise ImageClassificationException(e, sys) from e

    @staticmethod
    def _prepare_base_model(
        model: tf.keras.Model,
        freeze_all: bool,
        freeze_till: int,
        classes: int,
        learning_rate: float,
    ):
        if freeze_all:
            for layer in model.layers:
                layer.trainable = False
        elif (freeze_till is not None) and (freeze_till > 0):
            for layer in model.layers[:-freeze_till]:
                layer.trainable = False

        flatten_in = tf.keras.layers.Flatten()(model.output)
        dense = tf.keras.layers.Dense(units=classes, activation="sigmoid")(flatten_in)

        full_model = tf.keras.models.Model(inputs=model.inputs, outputs=dense)

        full_model.compile(
            optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                tf.keras.metrics.Accuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        full_model.summary(print_fn=lambda x: logger.info(x))
        return full_model

    def get_updated_model(self):
        """
        Loads the base model from the artifacts directory,
        applies the necessary updates, and saves the updated model back to the artifacts directory.
        """
        with mlflow.start_run(nested=True, run_name="Preparing Base Model"):
            try:
                self.base_model = self.get_base_model()
                self.model = self._prepare_base_model(
                    model=self.base_model,
                    freeze_all=self.config.freeze_all,
                    freeze_till=self.config.freeze_till,
                    classes=self.config.classes,
                    learning_rate=self.config.learning_rate,
                )

                logger.info("Saving the updated model into the artifacts folder.")
                self.config.updated_base_model_path.parent.mkdir(
                    parents=True, exist_ok=True
                )
                save_model(path=self.config.updated_base_model_path, model=self.model)

                mlflow.log_params(
                    {
                        "freeze_all": self.config.freeze_all,
                        "freeze_till": self.config.freeze_till,
                        "classes": self.config.classes,
                        "learning_rate": self.config.learning_rate,
                    }
                )

            except Exception as e:
                mlflow.log_text(
                    traceback.format_exc(), "prepare_base_model_traceback.txt"
                )
                logger.exception("Exception occured while getting the updated model.")
                raise ImageClassificationException(e, sys) from e
