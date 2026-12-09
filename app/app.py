
import os
import time
import requests
import pandas as pd
import numpy as np
import joblib

from flask import Flask, render_template, request, jsonify
from sklearn.neighbors import BallTree


# ======================================================
# 1. APPLICATION SETUP
# ======================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

app = Flask(__name__)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "local_road_risk_model.pkl"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"ML model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

FEATURES = [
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

HEADERS = {
    "User-Agent": (
        "Vehicle-Aware-Journey-Predictor/1.0 "
        "(educational project)"
    )
}

# Request up to 5 alternatives.
# Maximum requested routes = 1 main + 5 alternatives.
MAX_ALTERNATIVES = 5
MAX_TOTAL_ROUTES = MAX_ALTERNATIVES + 1

# Limit the number of routes actually analyzed.
# Increase this only if your computer and data services
# can handle the additional processing.
MAX_ANALYZED_ROUTES = 6

# Public services can be slow or rate-limited.
REQUEST_TIMEOUT = 35


# ======================================================
# 2. CACHE
# ======================================================

GEOCODE_CACHE = {}
ROUTE_CACHE = {}

MAX_CACHE_SIZE = 5


# ======================================================
# 3. FIND LOCATION
# ======================================================

def get_coordinates(place):

    key = place.strip().lower()

    if key in GEOCODE_CACHE:
        print("Using cached location:", place)
        return GEOCODE_CACHE[key]

    print("Searching location:", place)

    url = "https://nominatim.openstreetmap.org/search"

    params = {
        "q": f"{place}, India",
        "format": "jsonv2",
        "limit": 5,
        "countrycodes": "in",
        "addressdetails": 1
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()
        results = response.json()

    except requests.RequestException as error:
        print("Location API error:", error)
        return None

    except ValueError:
        print("Invalid location response.")
        return None

    if not results:
        return None

    selected = None

    for item in results:

        address = item.get("address", {})

        if address.get("country_code") == "in":
            selected = item
            break

    if selected is None:
        return None

    location = {
        "latitude": float(selected["lat"]),
        "longitude": float(selected["lon"]),
        "display_name": selected.get(
            "display_name",
            place
        )
    }

    GEOCODE_CACHE[key] = location

    return location


# ======================================================
# 4. FIND ALTERNATIVE DRIVING ROUTES
# ======================================================

def get_route(start_location, end_location):

    start_lon = start_location["longitude"]
    start_lat = start_location["latitude"]

    end_lon = end_location["longitude"]
    end_lat = end_location["latitude"]

    coordinates_text = (
        f"{start_lon},{start_lat};"
        f"{end_lon},{end_lat}"
    )

    # Try more than one routing server.
    endpoints = [
        "https://router.project-osrm.org/route/v1/driving/",
        "https://routing.openstreetmap.de/routed-car/route/v1/driving/"
    ]

    raw_routes = []

    for endpoint in endpoints:

        url = endpoint + coordinates_text

        # Try requesting multiple alternatives first.
        alternative_options = [
            str(MAX_ALTERNATIVES),
            "true",
            "false"
        ]

        for alternative_value in alternative_options:

            params = {
                "overview": "full",
                "geometries": "geojson",
                "alternatives": alternative_value,
                "steps": "false"
            }

            try:

                print(
                    "\nTrying routing server:",
                    endpoint
                )

                print(
                    "Alternatives setting:",
                    alternative_value
                )

                response = requests.get(
                    url,
                    params=params,
                    headers=HEADERS,
                    timeout=REQUEST_TIMEOUT
                )

                response.raise_for_status()

                data = response.json()

                if data.get("code") != "Ok":

                    print(
                        "Routing response:",
                        data.get("code"),
                        data.get("message", "")
                    )

                    continue

                raw_routes = data.get("routes", [])

                if raw_routes:
                    break

            except requests.RequestException as error:

                print("Routing server error:", error)

            except ValueError:

                print("Invalid routing response.")

        if raw_routes:
            break

    if not raw_routes:
        print("No driving routes returned by routing servers.")
        return None

    routes = []
    seen_routes = set()

    for index, route in enumerate(
        raw_routes[:MAX_TOTAL_ROUTES]
    ):

        geometry = route.get("geometry", {})
        coordinates = geometry.get("coordinates", [])

        if not coordinates:
            continue

        # Remove duplicate route geometries.
        # This avoids showing the same route more than once.

        signature = (
            round(coordinates[0][0], 4),
            round(coordinates[0][1], 4),
            round(coordinates[-1][0], 4),
            round(coordinates[-1][1], 4),
            round(route.get("distance", 0) / 1000, 1)
        )

        if signature in seen_routes:
            continue

        seen_routes.add(signature)

        routes.append({

            "route_number": len(routes) + 1,

            "coordinates": coordinates,

            "distance": round(
                route["distance"] / 1000,
                2
            ),

            "time": round(
                route["duration"] / 60,
                2
            )

        })

    if not routes:
        return None

    print(
        "\nDifferent routes received:",
        len(routes)
    )

    return {
        "routes": routes
    }


# ======================================================
# 5. CREATE SEARCH BOXES
# ======================================================

def create_route_boxes(coordinates):

    if not coordinates:
        return []

    total_points = len(coordinates)

    # Use fewer points to reduce Overpass server load.
    sample_count = min(total_points, 16)

    indexes = np.linspace(
        0,
        total_points - 1,
        sample_count
    ).astype(int)

    points = [
        coordinates[index]
        for index in indexes
    ]

    radius = 0.006

    boxes = []

    for lon, lat in points:

        box = (
            lat - radius,
            lon - radius,
            lat + radius,
            lon + radius
        )

        duplicate = False

        for old_box in boxes:

            if (
                box[0] >= old_box[0]
                and box[1] >= old_box[1]
                and box[2] <= old_box[2]
                and box[3] <= old_box[3]
            ):
                duplicate = True
                break

        if not duplicate:
            boxes.append(box)

    return boxes


# ======================================================
# 6. GET ROAD DATA FOR ALL ROUTES
# ======================================================

def get_roads_for_routes(route_data_list):

    all_boxes = []

    # Collect search boxes from every route.
    for route_data in route_data_list:

        boxes = create_route_boxes(
            route_data["coordinates"]
        )

        all_boxes.extend(boxes)

    # Remove duplicate boxes.
    unique_boxes = []

    for box in all_boxes:

        is_duplicate = False

        for old_box in unique_boxes:

            if (
                box[0] >= old_box[0]
                and box[1] >= old_box[1]
                and box[2] <= old_box[2]
                and box[3] <= old_box[3]
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            unique_boxes.append(box)

    if not unique_boxes:
        return pd.DataFrame()

    print(
        "\nTotal road search areas:",
        len(unique_boxes)
    )

    road_filter = (
        "motorway|trunk|primary|secondary|tertiary|"
        "unclassified|residential|service|"
        "motorway_link|trunk_link|primary_link|"
        "secondary_link|tertiary_link"
    )

    query_parts = [
        "[out:json][timeout:60];",
        "("
    ]

    for south, west, north, east in unique_boxes:

        query_parts.append(
            f'way["highway"~"^({road_filter})$"]'
            f'({south:.5f},{west:.5f},'
            f'{north:.5f},{east:.5f});'
        )

    query_parts.append(");")
    query_parts.append("out tags center;")

    query = "\n".join(query_parts)

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter"
    ]

    elements = []

    for endpoint in endpoints:

        print("\nTrying road-data server:", endpoint)

        try:

            response = requests.post(
                endpoint,
                data=query,
                headers=HEADERS,
                timeout=(10, 90)
            )

            print(
                "Server status:",
                response.status_code
            )

            if response.status_code != 200:

                print(
                    "Server message:",
                    response.text[:200]
                )

                continue

            data = response.json()

            elements = data.get("elements", [])

            if elements:

                print(
                    "Road objects received:",
                    len(elements)
                )

                break

        except requests.RequestException as error:

            print("Road-data connection error:", error)

        except ValueError:

            print("Server returned invalid JSON.")

    if not elements:

        print("No road data received.")
        return pd.DataFrame()

    # Remove duplicate road IDs.
    unique_elements = {}

    for element in elements:

        road_id = element.get("id")

        if road_id is not None:
            unique_elements[road_id] = element

    rows = []

    for element in unique_elements.values():

        tags = element.get("tags", {})
        center = element.get("center")

        if not center:
            continue

        rows.append({

            "objectid": element.get("id"),

            "highway": tags.get(
                "highway",
                "unknown"
            ),

            "lanes": tags.get("lanes"),

            "maxspeed": tags.get("maxspeed"),

            "surface": tags.get(
                "surface",
                "unknown"
            ),

            "oneway": tags.get(
                "oneway",
                "unknown"
            ),

            "bridge": tags.get(
                "bridge",
                "unknown"
            ),

            "access": tags.get(
                "access",
                "unknown"
            ),

            "bicycle": tags.get(
                "bicycle",
                "unknown"
            ),

            "bus": tags.get(
                "bus",
                "unknown"
            ),

            "width": tags.get("width"),

            "latitude": center.get("lat"),

            "longitude": center.get("lon")

        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    df = df.drop_duplicates(
        subset=["objectid"]
    ).copy()

    numeric_columns = [
        "lanes",
        "maxspeed",
        "width",
        "latitude",
        "longitude"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    if df.empty:
        return pd.DataFrame()

    # Missing-value flags.
    df["lanes_missing"] = (
        df["lanes"].isna().astype(int)
    )

    df["maxspeed_missing"] = (
        df["maxspeed"].isna().astype(int)
    )

    df["width_missing"] = (
        df["width"].isna().astype(int)
    )

    df["surface_missing"] = (
        df["surface"].isna().astype(int)
    )

    # Fill missing numeric values.
    for column in ["lanes", "maxspeed", "width"]:

        median_value = df[column].median()

        if pd.isna(median_value):
            median_value = 0

        df[column] = df[column].fillna(
            median_value
        )

    # Fill missing text values.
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

        df[column] = (
            df[column]
            .fillna("unknown")
            .astype(str)
        )

    print(
        "\nUnique road records:",
        len(df)
    )

    # ML prediction.
    print("Running ML model...")

    df["anomaly"] = model.predict(
        df[FEATURES]
    )

    df["risk_level"] = df["anomaly"].apply(
        lambda value: (
            "High" if value == -1 else "Normal"
        )
    )

    print("ML prediction completed.")

    return df


# ======================================================
# 7. VEHICLE DIFFICULTY SCORE
# ======================================================

def calculate_score(row, vehicle):

    score = 0

    if row["lanes"] <= 1:
        score += 0.5

    rough_surfaces = [
        "unpaved",
        "gravel",
        "ground",
        "dirt",
        "sett"
    ]

    if str(row["surface"]).lower() in rough_surfaces:
        score += 0.8

    if row["maxspeed"] >= 80:
        score += 0.2

    if vehicle in ["Bus", "Truck"]:

        difficult_road_types = [
            "residential",
            "tertiary",
            "tertiary_link",
            "unclassified"
        ]

        if row["highway"] in difficult_road_types:
            score += 0.8

    if row["risk_level"] == "High":
        score += 0.5

    return round(score, 2)


# ======================================================
# 8. MATCH ROUTE WITH ROAD DATA
# ======================================================

def analyze_route(road_df, coordinates):

    if road_df.empty:
        return pd.DataFrame()

    road_locations = road_df[
        ["latitude", "longitude"]
    ].values

    tree = BallTree(
        np.radians(road_locations),
        metric="haversine"
    )

    route_locations = np.array([
        [point[1], point[0]]
        for point in coordinates
    ])

    distances, indexes = tree.query(
        np.radians(route_locations),
        k=1
    )

    matched_rows = []

    for i in range(len(route_locations)):

        road_index = indexes[i][0]

        row = road_df.iloc[road_index].copy()

        row["route_latitude"] = route_locations[i][0]
        row["route_longitude"] = route_locations[i][1]

        row["match_distance_km"] = (
            distances[i][0] * 6371
        )

        matched_rows.append(row)

    route_df = pd.DataFrame(matched_rows)

    # Ignore distant road matches.
    route_df = route_df[
        route_df["match_distance_km"] <= 1.0
    ].copy()

    route_df = route_df.drop_duplicates(
        subset=["objectid"]
    ).copy()

    return route_df


# ======================================================
# 9. PREPARE MAP SEGMENTS
# ======================================================

def prepare_segments(dataframe):

    result = []

    for _, row in dataframe.iterrows():

        result.append({

            "road_type": str(row["highway"]),

            "surface": str(row["surface"]),

            "risk": str(row["risk_level"]),

            "score": float(row["vehicle_score"]),

            "latitude": round(
                float(row["route_latitude"]),
                6
            ),

            "longitude": round(
                float(row["route_longitude"]),
                6
            )

        })

    return result


# ======================================================
# 10. ANALYZE ONE ROUTE
# ======================================================

def analyze_one_route(route_data, road_df, vehicle):

    route_df = analyze_route(
        road_df,
        route_data["coordinates"]
    )

    if route_df.empty:
        return None

    route_df["vehicle_score"] = route_df.apply(
        lambda row: calculate_score(row, vehicle),
        axis=1
    )

    difficult_df = route_df[
        route_df["vehicle_score"] >= 1.0
    ]

    unusual_df = route_df[
        route_df["risk_level"] == "High"
    ]

    unusual_only_df = route_df[
        (route_df["risk_level"] == "High")
        & (route_df["vehicle_score"] < 1.0)
    ]

    # Compare all four vehicle types.
    comparison = {}

    for test_vehicle in [
        "Bike",
        "Car",
        "Bus",
        "Truck"
    ]:

        scores = route_df.apply(
            lambda row: calculate_score(
                row,
                test_vehicle
            ),
            axis=1
        )

        comparison[test_vehicle] = int(
            (scores >= 1.0).sum()
        )

    difficult_count = len(difficult_df)

    if difficult_count == 0:

        recommendation = (
            "No segments crossed the current difficulty "
            "threshold. Follow road signs and drive carefully."
        )

    elif difficult_count <= 5:

        recommendation = (
            "A few difficult segments were detected. "
            "Take extra care on the marked sections."
        )

    else:

        recommendation = (
            "Several difficult segments were detected. "
            "Take extra care throughout the journey."
        )

    return {

        "route_number": route_data["route_number"],

        "distance": route_data["distance"],

        "time": route_data["time"],

        "total_segments": len(route_df),

        "high_risk_segments": len(unusual_df),

        "difficult_segments": difficult_count,

        "vehicle_comparison": comparison,

        "recommendation": recommendation,

        "route": route_data["coordinates"],

        "segments": prepare_segments(difficult_df),

        "unusual_segments": prepare_segments(
            unusual_only_df
        )

    }


# ======================================================
# 11. HOME PAGE
# ======================================================

@app.route("/")
def home():

    return render_template("index.html")


# ======================================================
# 12. PREDICTION API WITH ROUTE COMPARISON
# ======================================================

@app.route("/predict")
def predict():

    start = request.args.get(
        "start",
        ""
    ).strip()

    destination = request.args.get(
        "destination",
        ""
    ).strip()

    vehicle = request.args.get(
        "vehicle",
        ""
    ).strip()

    # Input validation.
    if not start or not destination:

        return jsonify({
            "error": "Please enter both locations."
        }), 400

    if start.lower() == destination.lower():

        return jsonify({
            "error": (
                "Start and destination must be different."
            )
        }), 400

    if vehicle not in [
        "Bike",
        "Car",
        "Bus",
        "Truck"
    ]:

        return jsonify({
            "error": "Please select a valid vehicle."
        }), 400

    cache_key = (
        start.lower(),
        destination.lower()
    )

    print("\n================================")
    print("NEW JOURNEY")
    print("Start:", start)
    print("Destination:", destination)
    print("Vehicle:", vehicle)
    print("================================")

    # --------------------------------------------------
    # CHECK CACHE
    # --------------------------------------------------

    if cache_key in ROUTE_CACHE:

        print("Using cached routes and road data.")

        cached = ROUTE_CACHE[cache_key]

        route_data_list = cached["route_data_list"]

        road_df = cached["road_df"].copy()

        start_name = cached["start_name"]

        destination_name = cached["destination_name"]

    else:

        print("Finding locations...")

        start_location = get_coordinates(start)
        end_location = get_coordinates(destination)

        if not start_location:

            return jsonify({
                "error": (
                    f"Could not find {start} in India. "
                    "Try adding the city or state name."
                )
            }), 400

        if not end_location:

            return jsonify({
                "error": (
                    f"Could not find {destination} in India. "
                    "Try adding the city or state name."
                )
            }), 400

        start_name = start_location["display_name"]
        destination_name = end_location["display_name"]

        print("Finding alternative driving routes...")

        route_response = get_route(
            start_location,
            end_location
        )

        if not route_response:

            return jsonify({
                "error": (
                    "The routing service could not find a "
                    "driving route. Please try again later "
                    "or use more specific location names."
                )
            }), 503

        route_data_list = route_response["routes"]

        print(
            "Routes received:",
            len(route_data_list)
        )

        # --------------------------------------------------
        # GET ROAD DATA ONCE FOR ALL ROUTES
        # --------------------------------------------------

        print(
            "\nCollecting road data for all available routes..."
        )

        road_df = get_roads_for_routes(
            route_data_list
        )

        if road_df.empty:

            return jsonify({
                "error": (
                    "Road data could not be collected. "
                    "OpenStreetMap servers may be busy. "
                    "Please try again later."
                )
            }), 503

        # Save results in cache.
        ROUTE_CACHE[cache_key] = {

            "route_data_list": route_data_list,

            "road_df": road_df.copy(),

            "start_name": start_name,

            "destination_name": destination_name

        }

        if len(ROUTE_CACHE) > MAX_CACHE_SIZE:

            oldest_key = next(iter(ROUTE_CACHE))

            del ROUTE_CACHE[oldest_key]

    # --------------------------------------------------
    # ANALYZE EVERY ROUTE
    # --------------------------------------------------

    analyzed_routes = []

    for route_data in route_data_list[
        :MAX_ANALYZED_ROUTES
    ]:

        print(
            "\nAnalyzing Route",
            route_data["route_number"]
        )

        result = analyze_one_route(
            route_data,
            road_df,
            vehicle
        )

        if result is not None:
            analyzed_routes.append(result)

    if not analyzed_routes:

        return jsonify({
            "error": (
                "The available routes could not be analyzed. "
                "Please try another journey."
            )
        }), 503

    # --------------------------------------------------
    # CREATE ROUTE COMPARISON
    # --------------------------------------------------

    alternative_routes = []

    for result in analyzed_routes:

        alternative_routes.append({

            "route_number": result["route_number"],

            "distance": result["distance"],

            "time": result["time"],

            "total_segments": result["total_segments"],

            "high_risk_segments": result["high_risk_segments"],

            "difficult_segments": result["difficult_segments"],

            "vehicle": vehicle,

            "recommendation": result["recommendation"]

        })

    # --------------------------------------------------
    # SELECT RECOMMENDED ROUTE
    # --------------------------------------------------

    # This is a project-specific recommendation based on
    # the fewest rule-based difficult sections, then time.
    # It is not a guarantee of the safest route.

    recommended_route = min(
        analyzed_routes,
        key=lambda item: (
            item["difficult_segments"],
            item["time"]
        )
    )

    # Use the first route as the initial map route.
    main_result = analyzed_routes[0]

    print(
        "\nSuccessfully analyzed routes:",
        len(analyzed_routes)
    )

    print(
        "Recommended route:",
        recommended_route["route_number"]
    )

    # --------------------------------------------------
    # FINAL RESPONSE
    # --------------------------------------------------

    return jsonify({

        "start_name": start_name,

        "destination_name": destination_name,

        "distance": main_result["distance"],

        "time": main_result["time"],

        "vehicle": vehicle,

        "total_segments": main_result["total_segments"],

        "high_risk_segments": main_result["high_risk_segments"],

        "difficult_segments": main_result["difficult_segments"],

        "vehicle_comparison": main_result["vehicle_comparison"],

        "recommendation": main_result["recommendation"],

        "route": main_result["route"],

        "segments": main_result["segments"],

        "unusual_segments": main_result["unusual_segments"],

        "alternative_routes": alternative_routes,

        "recommended_route_number": (
            recommended_route["route_number"]
        ),

        # Full information for selecting routes on the frontend.
        "route_options": analyzed_routes,

        "routes_received": len(route_data_list),

        "routes_analyzed": len(analyzed_routes)

    })


# ======================================================
# 13. RUN APPLICATION
# ======================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        threaded=False
    )
