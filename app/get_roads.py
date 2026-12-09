import requests
import json
import os

url = "https://services-eu1.arcgis.com/zci5bUiJ8olAal7N/arcgis/rest/services/OSM_Highways_AS/FeatureServer/0/query"

road_types = [
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "unclassified"
]

all_features = []

for road_type in road_types:

    params = {
        "where": f"highway = '{road_type}'",
        "outFields": "*",
        "returnGeometry": "true",
        "resultRecordCount": 200,
        "f": "geojson"
    }

    response = requests.get(url, params=params)

    if response.status_code == 200:

        data = response.json()

        features = data.get("features", [])

        print(road_type, ":", len(features), "roads")

        all_features.extend(features)

    else:
        print("Error:", response.status_code)


os.makedirs("data", exist_ok=True)

output = {
    "type": "FeatureCollection",
    "features": all_features
}

with open(
    "data/roads_with_coordinates.geojson",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        output,
        file,
        indent=2
    )


print("\n===================================")
print("ROAD DATA WITH COORDINATES CREATED")
print("===================================")

print("Total road segments:", len(all_features))

print("Saved:")
print("data/roads_with_coordinates.geojson")