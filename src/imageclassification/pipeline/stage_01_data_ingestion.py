from src.imageclassification.config.configuration import ConfigurationManager
from src.imageclassification.components.data_ingestion import DataIngestion

class DataIngestionTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        ingestion_config = config.get_ingestion_config()
        data_ingestion = DataIngestion(
            config=ingestion_config
        )
        data_ingestion.download_file()
        data_ingestion.unzip_file()
        data_ingestion._split_train_test_dataset()