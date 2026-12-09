import json
import pandas as pd

with open("data/local_roads.geojson", "r", encoding="utf-8") as file:
    data = json.load(file)

rows = []

for feature in data["features"]:

    properties = feature["properties"]

    geometry = feature["geometry"]

    coordinates = geometry["coordinates"]

    # Calculate approximate center
    lats = [p[1] for p in coordinates]
    lons = [p[0] for p in coordinates]

    properties["latitude"] = sum(lats) / len(lats)
    properties["longitude"] = sum(lons) / len(lons)

    rows.append(properties)


df = pd.DataFrame(rows)


# Keep useful columns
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
    "latitude",
    "longitude"
]

df = df[columns]


# Convert numbers
for column in [
    "lanes",
    "maxspeed",
    "width",
    "latitude",
    "longitude"
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# Missing indicators
df["lanes_missing"] = df["lanes"].isna().astype(int)
df["maxspeed_missing"] = df["maxspeed"].isna().astype(int)
df["width_missing"] = df["width"].isna().astype(int)
df["surface_missing"] = df["surface"].isna().astype(int)


# Fill numeric missing values
for column in ["lanes", "maxspeed", "width"]:

    df[column] = df[column].fillna(
        df[column].median()
    )


# Fill text missing values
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


# Save
df.to_csv(
    "data/local_roads_ml.csv",
    index=False
)


print("===================================")
print("LOCAL ML DATASET CREATED")
print("===================================")

print("Total roads:", len(df))

print("\nRoad types:")
print(df["highway"].value_counts().head(15))

print("\nSurface types:")
print(df["surface"].value_counts().head(10))

print("\nSaved:")
print("data/local_roads_ml.csv")
