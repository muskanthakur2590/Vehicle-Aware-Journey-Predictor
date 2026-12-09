import json
import pandas as pd
import math

# Load route
with open("data/roads_with_coordinates.geojson", "r", encoding="utf-8") as file:
    road_data = json.load(file)

# Load ML predictions
predictions = pd.read_csv("data/road_predictions.csv")

# ---------------------------------
# Find center of each road segment
# ---------------------------------

road_points = []

for feature in road_data["features"]:

    geometry = feature.get("geometry")

    if not geometry:
        continue

    coordinates = geometry.get("coordinates", [])

    if not coordinates:
        continue

    # Handle LineString
    if geometry["type"] == "LineString":

        lons = [point[0] for point in coordinates]
        lats = [point[1] for point in coordinates]

        center_lon = sum(lons) / len(lons)
        center_lat = sum(lats) / len(lats)

        road_points.append({
            "objectid": feature["properties"].get("objectid"),
            "latitude": center_lat,
            "longitude": center_lon
        })


road_coordinates = pd.DataFrame(road_points)

print("Road segments with coordinates:",
      len(road_coordinates))


# ---------------------------------
# Connect coordinates with ML data
# ---------------------------------

merged = predictions.merge(
    road_coordinates,
    on="objectid",
    how="left"
)


# ---------------------------------
# Check results
# ---------------------------------

print("\n===================================")
print("ROUTE MATCHING DATA READY")
print("===================================")

print("Total ML roads:", len(predictions))

print("Roads with coordinates:",
      merged["latitude"].notna().sum())

print("\nPrediction results:")
print(merged["risk_level"].value_counts())


# Save
merged.to_csv(
    "data/roads_final.csv",
    index=False
)

print("\nSaved:")
print("data/roads_final.csv")