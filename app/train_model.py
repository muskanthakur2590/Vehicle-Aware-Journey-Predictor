import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest


# Load LOCAL road data
df = pd.read_csv("data/local_roads_ml.csv")


features = [
    "highway",
    "lanes",
    "maxspeed",
    "surface",
    "oneway",
    "bridge",
    "access",
    "bicycle",
    "bus",
    "width",
    "lanes_missing",
    "maxspeed_missing",
    "width_missing",
    "surface_missing"
]

X = df[features]


categorical_features = [
    "highway",
    "surface",
    "oneway",
    "bridge",
    "access",
    "bicycle",
    "bus"
]

numeric_features = [
    "lanes",
    "maxspeed",
    "width",
    "lanes_missing",
    "maxspeed_missing",
    "width_missing",
    "surface_missing"
]


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# OUR ML MODEL
model = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42
)


pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# Train ML
pipeline.fit(X)


# Predict
df["anomaly"] = pipeline.predict(X)

df["risk_level"] = df["anomaly"].apply(
    lambda x: "High" if x == -1 else "Normal"
)


# Save predictions
df.to_csv(
    "data/local_road_predictions.csv",
    index=False
)


# Save ML model
joblib.dump(
    pipeline,
    "models/local_road_risk_model.pkl"
)


print("===================================")
print("LOCAL ML MODEL TRAINED")
print("===================================")

print("Total roads:", len(df))

print("\nML predictions:")
print(df["risk_level"].value_counts())

print("\nModel saved:")
print("models/local_road_risk_model.pkl")

print("\nPredictions saved:")
print("data/local_road_predictions.csv")