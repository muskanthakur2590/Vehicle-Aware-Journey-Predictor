import requests
import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree

# -----------------------------------
# 1. START AND DESTINATION
# -----------------------------------

start = "Chandigarh"
destination = "Panchkula"


# -----------------------------------
# 2. GET COORDINATES
# -----------------------------------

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

    return (
        float(data[0]["lat"]),
        float(data[0]["lon"])
    )


start_coordinates = get_coordinates(start)
destination_coordinates = get_coordinates(destination)

print("Start:", start_coordinates)
print("Destination:", destination_coordinates)


# -----------------------------------
# 3. GET ROUTE
# -----------------------------------

start_lon = start_coordinates[1]
start_lat = start_coordinates[0]

destination_lon = destination_coordinates[1]
destination_lat = destination_coordinates[0]

route_url = (
    "https://router.project-osrm.org/route/v1/driving/"
    f"{start_lon},{start_lat};"
    f"{destination_lon},{destination_lat}"
)

params = {
    "overview": "full",
    "geometries": "geojson"
}

response = requests.get(
    route_url,
    params=params
)

route_data = response.json()

if route_data["code"] != "Ok":

    print("Route could not be found.")
    exit()


route = route_data["routes"][0]

distance_km = route["distance"] / 1000
duration_min = route["duration"] / 60

route_coordinates = route["geometry"]["coordinates"]


print("\n==============================")
print("ROUTE FOUND")
print("==============================")

print(
    "Distance:",
    round(distance_km, 2),
    "km"
)

print(
    "Estimated time:",
    round(duration_min, 2),
    "minutes"
)

print(
    "Route points:",
    len(route_coordinates)
)


# -----------------------------------
# 4. LOAD LOCAL ML PREDICTIONS
# -----------------------------------

df = pd.read_csv(
    "data/local_road_predictions.csv"
)

print("\nLocal road dataset:", len(df))


# -----------------------------------
# 5. CREATE ROAD COORDINATES
# -----------------------------------

road_coordinates = df[
    ["latitude", "longitude"]
].values


# Convert degrees to radians
road_radians = np.radians(road_coordinates)

route_lat_lon = np.array(
    [
        [point[1], point[0]]
        for point in route_coordinates
    ]
)

route_radians = np.radians(route_lat_lon)


# -----------------------------------
# 6. FIND NEAREST ROAD
# -----------------------------------

tree = BallTree(
    road_radians,
    metric="haversine"
)

distances, indexes = tree.query(
    route_radians,
    k=1
)


# -----------------------------------
# 7. MATCH ROUTE TO ROADS
# -----------------------------------

matched_rows = []

for i in range(len(route_coordinates)):

    road_index = indexes[i][0]

    road = df.iloc[road_index]

    matched_rows.append(
        {
            "route_point": i + 1,
            "latitude": route_lat_lon[i][0],
            "longitude": route_lat_lon[i][1],
            "road_id": road["objectid"],
            "road_type": road["highway"],
            "surface": road["surface"],
            "lanes": road["lanes"],
            "maxspeed": road["maxspeed"],
            "risk_level": road["risk_level"]
        }
    )


route_df = pd.DataFrame(
    matched_rows
)


# -----------------------------------
# 8. REMOVE DUPLICATE ROADS
# -----------------------------------

route_roads = route_df.drop_duplicates(
    subset=["road_id"]
).copy()


# -----------------------------------
# 9. DISPLAY RESULTS
# -----------------------------------

print("\n==============================")
print("ROUTE ML PREDICTION")
print("==============================")

print(
    "Unique roads matched:",
    len(route_roads)
)

print("\nRoad types:")

print(
    route_roads["road_type"].value_counts()
)

print("\nRisk levels:")

print(
    route_roads["risk_level"].value_counts()
)


# -----------------------------------
# 10. SHOW HIGH-RISK SEGMENTS
# -----------------------------------

high_risk = route_roads[
    route_roads["risk_level"] == "High"
]


print("\n==============================")
print("HIGH-RISK ROAD SEGMENTS")
print("==============================")


if len(high_risk) == 0:

    print(
        "No anomalous road segments found."
    )

else:

    print(
        high_risk[
            [
                "road_id",
                "road_type",
                "surface",
                "lanes",
                "maxspeed",
                "latitude",
                "longitude"
            ]
        ].to_string(index=False)
    )


# -----------------------------------
# 11. SAVE RESULTS
# -----------------------------------

route_roads.to_csv(
    "data/local_route_predictions.csv",
    index=False
)


print("\n==============================")
print("ROUTE ANALYSIS COMPLETE")
print("==============================")

print(
    "Saved:",
    "data/local_route_predictions.csv"
)