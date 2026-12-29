from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger
from box import ConfigBox
from ensure import ensure_annotations
from typing import Any
import joblib
import yaml
import json
from pathlib import Path
import tensorflow as tf
import sys
import os


@ensure_annotations
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    """
    reads the yaml file from the path provided and returns the output as ConfigBox type

    Args:
        path_to_yaml (Path): path to the yaml file
    Raises:
        ValueError: if yaml file is empty
    Return:
        ConfigBox: ConfigBox type
    """
    try:
        with open(file=path_to_yaml, mode="r") as yamlfile:
            content = yaml.safe_load(yamlfile)
            logger.info(f"YAML file loaded successfully from: {path_to_yaml}")

            if not content:
                raise ValueError("YAML file is empty...")

        return ConfigBox(content)
    except Exception as e:
        logger.exception("Exception occured while reading the yaml file.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def create_directories(list_of_directories: list, verbose: bool = True):
    """
    creates the directories mentioned in the list

    Args:
        list_of_directories (list): list of directories to be created
        verbose (bool):
            if true:
                - logs directory created
    """
    try:
        if len(list_of_directories) == 0:
            raise ValueError("List of directories to be created should not be empty.")

        for dir in list_of_directories:
            os.makedirs(dir, exist_ok=True)

            if verbose:
                logger.info(f"Directory created: {dir}")
    except Exception as e:
        logger.exception("Exception occured while creating the directory.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def save_json(path_to_json: Path, data: dict):
    """
    saves the data in json format to the path provided

    Args:
        path_to_json (Path): save location of the json file
        data (dict): data to be saved in json format
    """
    try:
        with open(file=path_to_json, mode="w") as jsonfile:
            json.dump(data, jsonfile, indent=4)
            logger.info(f"JSON file saved successfully at: {path_to_json}")
    except Exception as e:
        logger.exception("Exception occured while saving the jsonfile.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def load_json(path_to_json: Path) -> ConfigBox:
    """
    loads the data from the path provided and returns the output as ConfigBox

    Args:
        path_to_json (Path): path to the jsonfile
    Return:
        ConfigBox: ConfigBox type
    """
    try:
        with open(file=path_to_json, mode="r") as jsonfile:
            data = json.load(jsonfile)
            logger.info(f"JSON file loaded successfully from: {path_to_json}")

        return ConfigBox(data)
    except Exception as e:
        logger.exception("Exception occured while loading the json file.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def save_bin(path_to_bin: Path, data: Any):
    """
    saves the data in binary format to the path provided

    Args:
        path_to_bin (Path): save location of the binary file
        data (Any): data to be saved in binary format
    """
    try:
        joblib.dump(value=data, filename=path_to_bin)
        logger.info(f"Binary file saved at: {path_to_bin}")
    except Exception as e:
        logger.exception("Exception occured while saving the binary file.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def load_bin(path_to_bin: Path):
    """
    loads the binary file from the path provided and returns it as output

    Args:
        path_to_bin (Path): path to the binary file
    Return:
        - binary file
    """
    try:
        bin = joblib.load(filename=path_to_bin)
        logger.info(f"Binary file successfully loaded from: {path_to_bin}")
        return bin
    except Exception as e:
        logger.exception("Exception occured while loading the binary file.")
        raise ImageClassificationException(e, sys) from e


def save_model(model: tf.keras.Model, path: Path):
    """
    saves the model to the path provided

    Args:
        model (tf.keras.Model): model to be saved
        filepath (path): save path for the model
    """
    try:
        model.save(filepath=path)
        logger.info(f"Model saved successfully at: {path}")
    except Exception as e:
        logger.exception("Exception occured while saving the model.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def get_size(filepath: Path):
    """
    fetches the file from the path provided and returns the size of the file in KB

    Args:
        filepath (Path): path of the file to get the size
    Return:
        - size in KB
    """
    try:
        size_in_kb = round(os.path.getsize(filepath) / 1024)
        logger.info(f"~ {size_in_kb} KB")
        return f"~ {size_in_kb} KB"
    except Exception as e:
        logger.exception("Exception occured while getting the size of the file.")
        raise ImageClassificationException(e, sys) from e
