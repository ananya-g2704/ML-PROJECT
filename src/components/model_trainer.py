import os
import pickle
import random
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

# ---------------- CREATE DATASET ----------------

food_types = [
    "Vegetarian",
    "Non-Vegetarian",
    "Dessert",
    "Snacks"
]

event_types = [
    "Wedding",
    "Birthday",
    "Corporate",
    "Festival"
]

seasons = [
    "Summer",
    "Winter",
    "Rainy"
]

data = []

for _ in range(1000):

    food_type = random.choice(food_types)

    quantity = random.randint(50, 500)

    event = random.choice(event_types)

    season = random.choice(seasons)

    # realistic wastage formula
    wastage = quantity * random.uniform(0.08, 0.25)

    if event == "Wedding":
        wastage += 15

    if season == "Summer":
        wastage += 10

    if food_type == "Dessert":
        wastage += 5

    wastage = round(wastage, 2)

    data.append([
        food_type,
        quantity,
        event,
        season,
        wastage
    ])

# ---------------- DATAFRAME ----------------

df = pd.DataFrame(
    data,
    columns=[
        "Type of Food",
        "Quantity of Food",
        "Event Type",
        "Seasonality",
        "Wastage Food Amount"
    ]
)

# save dataset
os.makedirs("notebook/data", exist_ok=True)

df.to_csv(
    "notebook/data/food_wastage_data.csv",
    index=False
)

print("Dataset Created Successfully")

# ---------------- FEATURES ----------------

X = df[
    [
        "Type of Food",
        "Quantity of Food",
        "Event Type",
        "Seasonality"
    ]
].copy()

# ---------------- TARGET ----------------

y = df["Wastage Food Amount"]

# ---------------- LABEL ENCODING ----------------

label_encoders = {}

categorical_cols = [
    "Type of Food",
    "Event Type",
    "Seasonality"
]

for col in categorical_cols:

    le = LabelEncoder()

    X[col] = le.fit_transform(
        X[col].astype(str)
    )

    label_encoders[col] = le

# ---------------- SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

# ---------------- TRAIN ----------------

model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------

preds = model.predict(X_test)

score = r2_score(y_test, preds)

print("\nR2 Score:", round(score, 4))

# ---------------- SAVE MODEL ----------------

os.makedirs(
    "notebook/artifacts",
    exist_ok=True
)

with open(
    "notebook/artifacts/model.pkl",
    "wb"
) as f:

    pickle.dump(
        {
            "model": model,
            "label_encoders": label_encoders
        },
        f
    )

print("\nModel saved successfully")