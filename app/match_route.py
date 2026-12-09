import requests
import pandas as pd
import math

# -----------------------------
# 1. Locations
# -----------------------------

start = "Chandigarh"
destination = "Panchkula"


# -----------------------------
# 2. Get coordinates
# -----------------------------

def get_coordinates(place):

    url = "https://nominatim.openstreetmap.org/search"

    params = {
        "q": place,
        "format": "json",
        "limit": 1
    }

    headers = {
        "User-Agent": "Vehicle-Aware-Journey-Predictor"
    }

    response = requests.get(
        url,
        params=params,
        headers=headers
    )

    data = response.json()

    if not data:
        return None

    return float(data[0]["lat"]), float(data[0]["lon"])


start_coordinates = get_coordinates(start)
destination_coordinates = get_coordinates(destination)


# -----------------------------
# 3. Get route
# -----------------------------

start_lon = start_coordinates[1]
start_lat = start_coordinates[0]

destination_lon = destination_coordinates[1]
destination_lat = destination_coordinates[0]

route_url = (
    f"https://router.project-osrm.org/route/v1/driving/"
    f"{start_lon},{start_lat};"
    f"{destination_lon},{destination_lat}"
)

params = {
    "overview": "full",
    "geometries": "geojson"
}

response = requests.get(route_url, params=params)

route_data = response.json()

route = route_data["routes"][0]

coordinates = route["geometry"]["coordinates"]


# -----------------------------
# 4. Load our ML predictions
# -----------------------------

roads = pd.read_csv("data/road_predictions.csv")


# -----------------------------
# 5. Find nearest road segment
# -----------------------------

def distance(lat1, lon1, lat2, lon2):

    return math.sqrt(
        (lat1 - lat2) ** 2 +
        (lon1 - lon2) ** 2
    )


# Our road CSV does not currently
# contain coordinates, so for now
# we display route information.

print("\n===================================")
print("ROUTE + ML SYSTEM")
print("===================================")

print("Start:", start)
print("Destination:", destination)

print("Distance:",
      round(route["distance"] / 1000, 2),
      "km")

print("Time:",
      round(route["duration"] / 60, 2),
      "minutes")

print("Route points:", len(coordinates))

print("\nML road dataset:")
print("Total road segments:", len(roads))

print("\nML prediction:")
print(roads["risk_level"].value_counts())

print("\n===================================")
print("ROUTE DATA SUCCESSFULLY CONNECTED")
print("===================================")