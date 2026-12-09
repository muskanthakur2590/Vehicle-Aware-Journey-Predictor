import json
import pandas as pd

# Read road data
with open("data/roads_vehicle.geojson", "r", encoding="utf-8") as file:
    data = json.load(file)

rows = []

for feature in data["features"]:
    rows.append(feature["properties"])

df = pd.DataFrame(rows)

# Useful road features
columns = [
    "objectid",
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
    "Shape__Length"
]

df = df[columns]

# Convert numeric values
df["lanes"] = pd.to_numeric(df["lanes"], errors="coerce")
df["maxspeed"] = pd.to_numeric(df["maxspeed"], errors="coerce")
df["width"] = pd.to_numeric(df["width"], errors="coerce")
df["Shape__Length"] = pd.to_numeric(
    df["Shape__Length"],
    errors="coerce"
)

# Remember which values were originally missing
df["lanes_missing"] = df["lanes"].isna().astype(int)
df["maxspeed_missing"] = df["maxspeed"].isna().astype(int)
df["width_missing"] = df["width"].isna().astype(int)
df["surface_missing"] = df["surface"].isna().astype(int)

# Fill missing numeric values
df["lanes"] = df["lanes"].fillna(df["lanes"].median())
df["maxspeed"] = df["maxspeed"].fillna(df["maxspeed"].median())
df["width"] = df["width"].fillna(df["width"].median())
df["Shape__Length"] = df["Shape__Length"].fillna(
    df["Shape__Length"].median()
)

# Fill missing text values
text_columns = [
    "highway",
    "surface",
    "oneway",
    "bridge",
    "access",
    "bicycle",
    "bus"
]

for column in text_columns:
    df[column] = df[column].fillna("unknown")

# Save cleaned ML dataset
df.to_csv("data/roads_ml.csv", index=False)

print("===================================")
print("ML DATASET CREATED")
print("===================================")

print("Total road segments:", len(df))

print("\nRoad types:")
print(df["highway"].value_counts())

print("\nSurface types:")
print(df["surface"].value_counts())

print("\nSpeed values:")
print(df["maxspeed"].value_counts().head(10))

print("\nLane values:")
print(df["lanes"].value_counts())

print("\nMissing-value indicators:")
print(
    df[
        [
            "lanes_missing",
            "maxspeed_missing",
            "width_missing",
            "surface_missing"
        ]
    ].sum()
)

print("\nSaved to:")
print("data/roads_ml.csv")