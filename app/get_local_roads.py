import requests
import json
import os

# Chandigarh + Panchkula area
bbox = "30.65,76.70,30.80,76.95"

query = f"""
[out:json][timeout:60];
way["highway"]({bbox});
out tags geom;
"""

url = "https://overpass-api.de/api/interpreter"

response = requests.post(
    url,
    data=query,
    headers={
        "User-Agent": "Vehicle-Aware-Journey-Predictor"
    },
    timeout=120
)

print("Server status:", response.status_code)

if response.status_code != 200:
    print("Server error.")
    print(response.text[:500])
    exit()

try:
    data = response.json()
except Exception:
    print("Server did not return JSON.")
    print(response.text[:500])
    exit()

features = []

for way in data["elements"]:

    tags = way.get("tags", {})
    geometry = way.get("geometry", [])

    if not geometry:
        continue

    coordinates = [
        [point["lon"], point["lat"]]
        for point in geometry
    ]

    features.append({
        "type": "Feature",
        "properties": {
            "objectid": way["id"],
            "highway": tags.get("highway", "unknown"),
            "lanes": tags.get("lanes"),
            "maxspeed": tags.get("maxspeed"),
            "surface": tags.get("surface"),
            "oneway": tags.get("oneway"),
            "bridge": tags.get("bridge"),
            "access": tags.get("access"),
            "bicycle": tags.get("bicycle"),
            "bus": tags.get("bus"),
            "width": tags.get("width")
        },
        "geometry": {
            "type": "LineString",
            "coordinates": coordinates
        }
    })

os.makedirs("data", exist_ok=True)

with open(
    "data/local_roads.geojson",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "type": "FeatureCollection",
            "features": features
        },
        file,
        indent=2
    )

print("===================================")
print("LOCAL ROAD DATA CREATED")
print("===================================")
print("Total local roads:", len(features))
print("Saved: data/local_roads.geojson")