import os
import pickle
import pandas as pd


class PredictPipeline:

    def __init__(self):

        model_path = os.path.join(
            "notebook",
            "artifacts",
            "model.pkl"
        )

        with open(model_path, "rb") as file:

            data = pickle.load(file)

            self.model = data["model"]

            self.label_encoders = data["label_encoders"]

    def predict(self, features):

        # exact feature order used during training
        columns_order = [
            "Type of Food",
            "Quantity of Food",
            "Event Type",
            "Seasonality"
        ]

        # dataframe with correct order
        data = pd.DataFrame([features])

        data = data[columns_order]

        # categorical columns
        categorical_cols = [
            "Type of Food",
            "Event Type",
            "Seasonality"
        ]

        # encoding
        for col in categorical_cols:

            encoder = self.label_encoders[col]

            data[col] = encoder.transform(
                data[col].astype(str)
            )

        # prediction
        prediction = self.model.predict(data)

        return round(float(prediction[0]), 2)