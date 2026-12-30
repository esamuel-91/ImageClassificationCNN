from src.imageclassification.exception import ImageClassificationException
from src.imageclassification import logger
from src.imageclassification.config.configuration import DataIngestionConfig
import requests
import zipfile
from tqdm import tqdm
import sys
from pathlib import Path

from src.imageclassification.utils.common import get_size
import splitfolders


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    @staticmethod
    def _get_file_path(path: Path, URL: str):
        filename = Path(URL).name
        filepath = path / filename
        return filepath

    def download_file(self):
        """
        Checks the filepath is the downloaded file exists or not.
        If not then downloads the file from the source URL and saves the file into the artifacts folder.
        """
        try:
            logger.info(f"Fetching the file path...")
            filepath = self._get_file_path(
                path=self.config.local_data_path, URL=self.config.source_URL
            )

            logger.info(f"Checking if the file already exists or not!")
            if not filepath.exists():
                self.config.local_data_path.mkdir(parents=True, exist_ok=True)
                response = requests.get(
                    url=self.config.source_URL, timeout=60, stream=True
                )
                response.raise_for_status()

                total_size = int(response.headers.get("Content-Length", 0)) or None
                with (
                    open(file=filepath, mode="wb") as file,
                    tqdm(
                        desc="Download Started",
                        total=total_size,
                        unit="iB",
                        unit_scale=True,
                        unit_divisor=1024,
                    ) as progress_bar,
                ):
                    for chunk in response.iter_content(chunk_size=8192):
                        bytes_written = file.write(chunk)
                        progress_bar.update(bytes_written)

                    logger.info(
                        f"File successfully downloaded and saved at: {filepath}"
                    )
            else:
                logger.info(
                    f"File already exist and the size of the file is: {get_size(filepath)}"
                )
        except Exception as e:
            logger.exception("Exception occured while downloading the source file.")
            raise ImageClassificationException(e, sys) from e

    def unzip_file(self):
        """
        Checks if the extension of the downloaded file is zip or not
        if yes:
            - extracts the files in unzip dir
            else skips the extraction.
        """
        try:
            logger.info(f"Fetching filepath...")
            filepath = self._get_file_path(
                path=self.config.local_data_path, URL=self.config.source_URL
            )

            if filepath.suffix.lower() == ".zip":
                self.config.unzip_dir.parent.mkdir(parents=True, exist_ok=True)

                with zipfile.ZipFile(file=filepath, mode="r") as zip_ref:
                    for member in tqdm(zip_ref.infolist(), desc="Extracting Files"):
                        zip_ref.extract(member, self.config.unzip_dir)
                    logger.info(
                        f"Zipfile successfully extracted at: {self.config.unzip_dir}"
                    )
            else:
                logger.info(f"File is not a zipfile: Skipping Extraction")
        except Exception as e:
            logger.exception("Exception occured while extracting zipfiles.")
            raise ImageClassificationException(e, sys) from e

    def _split_train_test_dataset(self):
        """
        Splits the data into train and test dataset.
        """
        try:
            logger.info(f"Splitting the folder files...")
            input_dir = self.config.unzip_dir / "PetImages"
            if not input_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {input_dir}")
            for class_name in ["Cat", "Dog"]:
                class_path = input_dir / class_name

                if not class_path.is_dir():
                    raise FileNotFoundError(f"Class directory not found: {class_path}")
            self.config.splitted_dir.mkdir(parents=True, exist_ok=True)
            splitfolders.ratio(
                input=str(input_dir),
                output=str(self.config.splitted_dir),
                seed=42,
                ratio=(0.70, 0.10, 0.20),
                group_prefix=None,
            )
            logger.info("Dataset successfully split.")
        except Exception as e:
            logger.exception("Exception occured while splitting the data.")
            raise ImageClassificationException(e, sys) from e
