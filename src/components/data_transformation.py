import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src.exception import CustomException
import sys

class DataTransformation:

    def initiate_data_transformation(self, train_path, test_path):

        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            label_encoders = {}

            categorical_cols = ["Type of Food", "Event Type", "Seasonality"]

            for col in categorical_cols:
                le = LabelEncoder()

                train_df[col] = le.fit_transform(train_df[col])
                test_df[col] = le.transform(test_df[col])

                label_encoders[col] = le

            return train_df, test_df, label_encoders

        except Exception as e:
            raise CustomException(e, sys)