from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger
from src.imageclassification.config.configuration import TrainerConfig
import tensorflow as tf
from PIL import Image
import shutil
import mlflow
import traceback
import sys
from pathlib import Path

from src.imageclassification.utils.common import save_model


class ModelTrainer:
    IMAGE_EXTENSION = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".gif",
    }

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config

    def _compile_model(self):
        self.model.compile(
            optimizer=tf.keras.optimizers.RMSprop(
                learning_rate=self.config.TRAINER_PARAMS.learning_rate
            ),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

    logger.info("Model successfully recompiled with a fresh optimizer.")

    def get_final_model(self):
        """
        Loads the updated base model from the artifacts folder.
        """
        try:
            logger.info(f"Loading the final model...")
            self.model = tf.keras.models.load_model(
                filepath=self.config.updated_base_model_path, compile=False
            )

            return self.model

        except Exception as e:
            logger.exception("Exception occured while loading the final model.")
            raise ImageClassificationException(e, sys) from e

    def _quarentine_bad_images(self):

        bad_count = 0

        for dataset_path in [self.config.train_path, self.config.val_path]:
            dataset_path = Path(dataset_path)

            quarantine = dataset_path.parent / f"{dataset_path.name}_bad_images"
            quarantine.mkdir(parents=True, exist_ok=True)

            for path in dataset_path.rglob("*"):
                if not path.is_file():
                    continue

                if path.suffix.lower() not in self.IMAGE_EXTENSION:
                    continue

                try:
                    with Image.open(path) as img:
                        img.verify()

                    with Image.open(path) as img:
                        img.load()
                        img.convert("RGB")

                except Exception as e:
                    target = quarantine / path.relative_to(dataset_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(target))
                    bad_count += 1
                    logger.warning(f"Bad image quarantined: {path} | error: {e}")

        logger.info(f"Bad images successfully quarantined. Total: {bad_count}")
        return bad_count

    def train_val_datagenerator(self):
        datagenerator_kwargs = {
            "preprocessing_function": tf.keras.applications.resnet50.preprocess_input
        }

        dataflow_kwargs = {
            "target_size": self.config.TRAINER_PARAMS.image_shape[:-1],
            "batch_size": self.config.batch_size,
            "interpolation": self.config.TRAINER_PARAMS.interpolation,
            "class_mode": self.config.TRAINER_PARAMS.class_mode,
        }
        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=str(self.config.val_path),
            shuffle=False,
            **dataflow_kwargs,
        )
        if self.config.TRAINER_PARAMS.is_augmentation:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                rotation_range=self.config.TRAINER_PARAMS.rotation_range,
                shear_range=self.config.TRAINER_PARAMS.shear_range,
                zoom_range=self.config.TRAINER_PARAMS.zoom_range,
                zca_whitening=self.config.TRAINER_PARAMS.zca_whitening,
                horizontal_flip=self.config.TRAINER_PARAMS.horizontal_flip,
                width_shift_range=self.config.TRAINER_PARAMS.width_shift_range,
                **datagenerator_kwargs,
            )

            mlflow.log_params(
                {
                    "rotation_range": self.config.TRAINER_PARAMS.rotation_range,
                    "shear_range": self.config.TRAINER_PARAMS.shear_range,
                    "zoom_range": self.config.TRAINER_PARAMS.zoom_range,
                    "zca_whitening": self.config.TRAINER_PARAMS.zca_whitening,
                    "horizontal_flip": self.config.TRAINER_PARAMS.horizontal_flip,
                    "width_shift_range": self.config.TRAINER_PARAMS.width_shift_range,
                }
            )

        else:
            train_datagenerator = valid_datagenerator

        self.train_generator = train_datagenerator.flow_from_directory(
            directory=str(self.config.train_path),
            shuffle=True,
            **dataflow_kwargs,
        )

        logger.info("Training and validation generators created.")

        logger.info(f"Training samples: {self.train_generator.samples}")
        logger.info(f"Validation samples: {self.valid_generator.samples}")

        if self.train_generator.samples == 0:
            raise ValueError("Training dataset contains no images.")

        if self.valid_generator.samples == 0:
            raise ValueError("Validation dataset contains no images.")

        if self.train_generator.class_indices != self.valid_generator.class_indices:
            raise ValueError("Training and validation class indices do not match.")

        return self.train_generator, self.valid_generator

    def _early_stopping(self):
        callbacks = tf.keras.callbacks.EarlyStopping(
            monitor=self.config.TRAINER_PARAMS.monitor,
            min_delta=self.config.TRAINER_PARAMS.min_delta,
            patience=self.config.TRAINER_PARAMS.patience,
            verbose=self.config.TRAINER_PARAMS.verbose,
            restore_best_weights=self.config.TRAINER_PARAMS.restore_best_weights,
        )
        mlflow.log_params(
            {
                "monitor": self.config.TRAINER_PARAMS.monitor,
                "min_delta": self.config.TRAINER_PARAMS.min_delta,
                "patience": self.config.TRAINER_PARAMS.patience,
                "verbose": self.config.TRAINER_PARAMS.verbose,
                "restore_best_weights": self.config.TRAINER_PARAMS.restore_best_weights,
            }
        )
        return callbacks

    def initiate_training(self):
        """
        Validates images, creates generators and trains the model.
        Saves the model into the artifacts folder.
        """
        with mlflow.start_run(nested=True, run_name="Training Model"):
            try:
                logger.info(f"Starting image validation....")
                self._quarentine_bad_images()
                logger.info("Creating training and validation generators...")
                train_set, validation_set = self.train_val_datagenerator()
                logger.info(f"Loading the final model...")
                self.model = self.get_final_model()
                logger.info("Compiling the model...")
                self._compile_model()

                logger.info(f"Initializing training...")
                self.history = self.model.fit(
                    x=train_set,
                    epochs=self.config.epochs,
                    batch_size=self.config.batch_size,
                    validation_data=validation_set,
                    callbacks=[self._early_stopping()],
                )

                logger.info("Saving the trained model into the artifacts folder...")
                self.config.model_path.parent.mkdir(parents=True, exist_ok=True)
                save_model(path=self.config.model_path, model=self.model)

                mlflow.log_params(
                    {
                        "epochs": self.config.epochs,
                        "batch_size": self.config.batch_size,
                    }
                )

                return self.history

            except Exception as e:
                mlflow.log_text(traceback.format_exc(), "trainer_error_traceback.txt")
                logger.exception("Exception occured while initiating training.")
                raise ImageClassificationException(e, sys) from e
