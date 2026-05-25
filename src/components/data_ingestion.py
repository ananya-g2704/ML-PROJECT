import pandas as pd
import os
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException
import sys

class DataIngestion:
    def __init__(self):
        self.dataset_path = "notebook/data/food_wastage_data.csv"
        self.train_path = "notebook/artifacts/train.csv"
        self.test_path = "notebook/artifacts/test.csv"

    def initiate_data_ingestion(self):
        try:
            logging.info("Data ingestion started")

            df = pd.read_csv(self.dataset_path)

            os.makedirs("notebook/artifacts", exist_ok=True)

            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.train_path, index=False)
            test_set.to_csv(self.test_path, index=False)

            logging.info("Data ingestion completed")

            return self.train_path, self.test_path

        except Exception as e:
            raise CustomException(e, sys)