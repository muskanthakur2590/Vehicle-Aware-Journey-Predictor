import requests

start = "Chandigarh"
destination = "Panchkula"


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


# Get coordinates
start_coordinates = get_coordinates(start)
destination_coordinates = get_coordinates(destination)

print("Start:", start_coordinates)
print("Destination:", destination_coordinates)


# OSRM routing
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

if route_data["code"] == "Ok":

    route = route_data["routes"][0]

    distance_km = route["distance"] / 1000
    duration_min = route["duration"] / 60

    coordinates = route["geometry"]["coordinates"]

    print("\n==============================")
    print("ROUTE FOUND")
    print("==============================")

    print("Distance:", round(distance_km, 2), "km")
    print("Estimated time:", round(duration_min, 2), "minutes")
    print("Route points:", len(coordinates))

else:
    print("Route could not be found.")