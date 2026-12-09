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

if not os.path.isfile(MODEL_PATH):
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
        "VehicleAwareJourneyPredictor/1.0 "
        "(student project)"
    )
}

# Conservative settings for free hosting.
MAX_ANALYZED_ROUTES = 2
MAX_TOTAL_ROUTES = 2
MAX_ROUTE_SAMPLE_POINTS = 3
MAX_CACHE_SIZE = 2

REQUEST_TIMEOUT = 25
OVERPASS_TIMEOUT = 40

GEOCODE_CACHE = {}
ROUTE_CACHE = {}


# ======================================================
# 2. HELPER FUNCTIONS
# ======================================================

def error_response(message, status=400):
    return jsonify({"error": message}), status


def get_json(response):

    response.raise_for_status()

    try:
        return response.json()

    except ValueError as exc:
        raise ValueError(
            "External service returned invalid JSON."
        ) from exc


# ======================================================
# 3. FIND LOCATION
# ======================================================

def get_coordinates(place):

    key = place.strip().lower()

    if key in GEOCODE_CACHE:
        return GEOCODE_CACHE[key]

    params = {
        "q": f"{place}, India",
        "format": "jsonv2",
        "limit": 5,
        "countrycodes": "in",
        "addressdetails": 1
    }

    try:

        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params=params,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        results = get_json(response)

    except (requests.RequestException, ValueError) as exc:

        app.logger.warning(
            "Geocoding failed for %s: %s",
            place,
            exc
        )

        return None

    selected = next(
        (
            item for item in (results or [])
            if item.get(
                "address", {}
            ).get("country_code") == "in"
        ),
        None
    )

    if not selected:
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

    coordinates_text = (
        f'{start_location["longitude"]},'
        f'{start_location["latitude"]};'
        f'{end_location["longitude"]},'
        f'{end_location["latitude"]}'
    )

    servers = [
        "https://router.project-osrm.org/route/v1/driving/",
        "https://routing.openstreetmap.de/routed-car/route/v1/driving/"
    ]

    raw_routes = []

    for server in servers:

        try:

            response = requests.get(
                server + coordinates_text,
                params={
                    "overview": "full",
                    "geometries": "geojson",
                    "alternatives": "true",
                    "steps": "false"
                },
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT
            )

            data = get_json(response)

            if (
                data.get("code") == "Ok"
                and data.get("routes")
            ):

                raw_routes = data["routes"]
                break

        except (requests.RequestException, ValueError) as exc:

            app.logger.warning(
                "Routing server failed: %s",
                exc
            )

    routes = []
    seen = set()

    for route in raw_routes[:MAX_TOTAL_ROUTES]:

        coordinates = route.get(
            "geometry", {}
        ).get("coordinates", [])

        if not coordinates:
            continue

        signature = (
            round(coordinates[0][0], 4),
            round(coordinates[0][1], 4),
            round(coordinates[-1][0], 4),
            round(coordinates[-1][1], 4),
            round(
                route.get("distance", 0) / 1000,
                1
            )
        )

        if signature in seen:
            continue

        seen.add(signature)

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

    return {"routes": routes} if routes else None


# ======================================================
# 5. CREATE SMALL ROUTE SEARCH AREAS
# ======================================================

def create_route_boxes(coordinates):

    if not coordinates:
        return []

    count = min(
        len(coordinates),
        MAX_ROUTE_SAMPLE_POINTS
    )

    indexes = np.linspace(
        0,
        len(coordinates) - 1,
        count
    ).astype(int)

    radius = 0.006

    boxes = []

    for index in indexes:

        lon, lat = coordinates[index]

        boxes.append((

            max(-90, lat - radius),

            max(-180, lon - radius),

            min(90, lat + radius),

            min(180, lon + radius)

        ))

    return boxes


# ======================================================
# 6. GET OPENSTREETMAP ROAD DATA
# ======================================================

def get_roads_for_routes(route_list):

    boxes = []
    seen = set()

    for route in route_list[:MAX_ANALYZED_ROUTES]:

        route_boxes = create_route_boxes(
            route["coordinates"]
        )

        for box in route_boxes:

            key = tuple(
                round(value, 5)
                for value in box
            )

            if key not in seen:

                seen.add(key)
                boxes.append(box)

    if not boxes:
        return pd.DataFrame()

    road_filter = (
        "motorway|trunk|primary|secondary|tertiary|"
        "unclassified|residential|service|"
        "motorway_link|trunk_link|primary_link|"
        "secondary_link|tertiary_link"
    )

    servers = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter"
    ]

    unique_elements = {}

    for number, box in enumerate(boxes, start=1):

        south, west, north, east = box

        query = (
            f'[out:json][timeout:{OVERPASS_TIMEOUT}];'
            f'way["highway"~"^({road_filter})$"]'
            f'({south:.5f},{west:.5f},'
            f'{north:.5f},{east:.5f});'
            'out tags center;'
        )

        elements = []

        for server in servers:

            try:

                response = requests.post(
                    server,
                    data={"data": query},
                    headers=HEADERS,
                    timeout=(
                        10,
                        OVERPASS_TIMEOUT + 10
                    )
                )

                if response.status_code in (
                    429, 502, 503, 504
                ):

                    app.logger.warning(
                        "Overpass busy: HTTP %s",
                        response.status_code
                    )

                    continue

                data = get_json(response)

                elements = data.get(
                    "elements",
                    []
                )

                if elements:
                    break

            except (
                requests.RequestException,
                ValueError
            ) as exc:

                app.logger.warning(
                    "Overpass request failed: %s",
                    exc
                )

        for element in elements:

            road_id = element.get("id")

            if road_id is not None:
                unique_elements[road_id] = element

        if number < len(boxes):
            time.sleep(1)

    rows = []

    for element in unique_elements.values():

        tags = element.get("tags", {})
        center = element.get("center") or {}

        if (
            center.get("lat") is None
            or center.get("lon") is None
        ):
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

    # Extract numbers from values such as "50 km/h".
    for column in [
        "lanes",
        "maxspeed",
        "width",
        "latitude",
        "longitude"
    ]:

        extracted = (
            df[column]
            .astype(str)
            .str.extract(
                r"(\d+(?:\.\d+)?)",
                expand=False
            )
        )

        df[column] = pd.to_numeric(
            extracted,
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
        (
            df["surface"].isna()
            | (
                df["surface"].astype(str)
                == "unknown"
            )
        ).astype(int)
    )

    # Fill missing numeric values.
    for column in [
        "lanes",
        "maxspeed",
        "width"
    ]:

        median = df[column].median()

        df[column] = df[column].fillna(
            0 if pd.isna(median) else median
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

    # Machine-learning prediction.
    df["anomaly"] = model.predict(
        df[FEATURES]
    )

    df["risk_level"] = np.where(
        df["anomaly"] == -1,
        "High",
        "Normal"
    )

    return df


# ======================================================
# 7. VEHICLE DIFFICULTY SCORE
# ======================================================

def calculate_score(row, vehicle):

    score = 0.0

    if row["lanes"] <= 1:
        score += 0.5

    rough_surfaces = {
        "unpaved",
        "gravel",
        "ground",
        "dirt",
        "sett"
    }

    if str(row["surface"]).lower() in rough_surfaces:
        score += 0.8

    if row["maxspeed"] >= 80:
        score += 0.2

    if vehicle in ["Bus", "Truck"]:

        difficult_road_types = {
            "residential",
            "tertiary",
            "tertiary_link",
            "unclassified"
        }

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
    ].to_numpy(dtype=float)

    tree = BallTree(
        np.radians(road_locations),
        metric="haversine"
    )

    route_locations = np.array([
        [point[1], point[0]]
        for point in coordinates
    ], dtype=float)

    distances, indexes = tree.query(
        np.radians(route_locations),
        k=1
    )

    matched = []

    for i in range(len(route_locations)):

        road_index = indexes[i][0]

        row = road_df.iloc[road_index].copy()

        row["route_latitude"] = (
            route_locations[i][0]
        )

        row["route_longitude"] = (
            route_locations[i][1]
        )

        row["match_distance_km"] = (
            distances[i][0] * 6371.0
        )

        matched.append(row)

    result = pd.DataFrame(matched)

    result = result[
        result["match_distance_km"] <= 1.0
    ].copy()

    return result.drop_duplicates(
        subset=["objectid"]
    ).copy()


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
        lambda row: calculate_score(
            row,
            vehicle
        ),
        axis=1
    )

    difficult = route_df[
        route_df["vehicle_score"] >= 1.0
    ]

    unusual = route_df[
        route_df["risk_level"] == "High"
    ]

    unusual_only = route_df[
        (route_df["risk_level"] == "High")
        & (route_df["vehicle_score"] < 1.0)
    ]

    # Compare all four vehicle types.
    comparison = {}

    for vehicle_name in [
        "Bike",
        "Car",
        "Bus",
        "Truck"
    ]:

        scores = route_df.apply(
            lambda row: calculate_score(
                row,
                vehicle_name
            ),
            axis=1
        )

        comparison[vehicle_name] = int(
            (scores >= 1.0).sum()
        )

    count = len(difficult)

    if count == 0:

        message = (
            "No matched road sections crossed the current "
            "difficulty threshold. Follow road signs and "
            "drive carefully."
        )

    elif count <= 5:

        message = (
            "A few road sections crossed the current "
            "difficulty threshold. Take extra care on "
            "the marked sections."
        )

    else:

        message = (
            "Several road sections crossed the current "
            "difficulty threshold. Take extra care "
            "throughout the journey."
        )

    return {

        "route_number": route_data["route_number"],

        "distance": route_data["distance"],

        "time": route_data["time"],

        "total_segments": len(route_df),

        "high_risk_segments": len(unusual),

        "difficult_segments": count,

        "vehicle_comparison": comparison,

        "recommendation": message,

        "route": route_data["coordinates"],

        "segments": prepare_segments(difficult),

        "unusual_segments": prepare_segments(
            unusual_only
        )

    }


# ======================================================
# 11. HOME PAGE
# ======================================================

@app.route("/")
def home():

    return render_template("index.html")


# ======================================================
# 12. PREDICTION API
# ======================================================

@app.route("/predict", methods=["GET"])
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

    # Validate input.
    if not start or not destination:

        return error_response(
            "Please enter both locations.",
            400
        )

    if start.casefold() == destination.casefold():

        return error_response(
            "Start and destination must be different.",
            400
        )

    if vehicle not in [
        "Bike",
        "Car",
        "Bus",
        "Truck"
    ]:

        return error_response(
            "Please select a valid vehicle.",
            400
        )

    cache_key = (
        start.casefold(),
        destination.casefold()
    )

    try:

        # --------------------------------------------------
        # CHECK CACHE
        # --------------------------------------------------

        cached = ROUTE_CACHE.get(cache_key)

        if cached:

            route_list = cached["route_list"]

            roads = cached["roads"].copy()

            start_name = cached["start_name"]

            destination_name = cached["destination_name"]

        else:

            # --------------------------------------------------
            # FIND LOCATIONS
            # --------------------------------------------------

            start_location = get_coordinates(start)

            end_location = get_coordinates(destination)

            if not start_location:

                return error_response(
                    f"Could not find '{start}' in India. "
                    "Add the city or state name.",
                    400
                )

            if not end_location:

                return error_response(
                    f"Could not find '{destination}' in India. "
                    "Add the city or state name.",
                    400
                )

            start_name = start_location["display_name"]

            destination_name = (
                end_location["display_name"]
            )

            # --------------------------------------------------
            # FIND ROUTES
            # --------------------------------------------------

            route_response = get_route(
                start_location,
                end_location
            )

            if not route_response:

                return error_response(
                    "A driving route could not be found "
                    "right now. Please try later.",
                    503
                )

            route_list = route_response["routes"][
                :MAX_ANALYZED_ROUTES
            ]

            # --------------------------------------------------
            # COLLECT ROAD DATA
            # --------------------------------------------------

            roads = get_roads_for_routes(
                route_list
            )

            if roads.empty:

                return error_response(
                    "OpenStreetMap road-data servers did "
                    "not return road records. They may be "
                    "busy. Wait a few minutes and try again.",
                    503
                )

            # Save in cache.
            ROUTE_CACHE[cache_key] = {

                "route_list": route_list,

                "roads": roads.copy(),

                "start_name": start_name,

                "destination_name": destination_name

            }

            while len(ROUTE_CACHE) > MAX_CACHE_SIZE:

                ROUTE_CACHE.pop(
                    next(iter(ROUTE_CACHE))
                )

        # --------------------------------------------------
        # ANALYZE ROUTES
        # --------------------------------------------------

        analyzed = []

        for route in route_list[
            :MAX_ANALYZED_ROUTES
        ]:

            item = analyze_one_route(
                route,
                roads,
                vehicle
            )

            if item is not None:
                analyzed.append(item)

        if not analyzed:

            return error_response(
                "The route was found, but road records "
                "could not be matched. Try another journey "
                "or try again later.",
                503
            )

        # --------------------------------------------------
        # ROUTE COMPARISON
        # --------------------------------------------------

        alternatives = []

        for item in analyzed:

            alternatives.append({

                "route_number": item["route_number"],

                "distance": item["distance"],

                "time": item["time"],

                "total_segments": item["total_segments"],

                "high_risk_segments": (
                    item["high_risk_segments"]
                ),

                "difficult_segments": (
                    item["difficult_segments"]
                ),

                "vehicle": vehicle,

                "recommendation": item["recommendation"]

            })

        # --------------------------------------------------
        # RECOMMENDED ROUTE
        # --------------------------------------------------

        recommended = min(
            analyzed,
            key=lambda item: (
                item["difficult_segments"],
                item["time"]
            )
        )

        main = analyzed[0]

        # --------------------------------------------------
        # FINAL JSON RESPONSE
        # --------------------------------------------------

        return jsonify({

            "start_name": start_name,

            "destination_name": destination_name,

            "distance": main["distance"],

            "time": main["time"],

            "vehicle": vehicle,

            "total_segments": main["total_segments"],

            "high_risk_segments": (
                main["high_risk_segments"]
            ),

            "difficult_segments": (
                main["difficult_segments"]
            ),

            "vehicle_comparison": (
                main["vehicle_comparison"]
            ),

            "recommendation": main["recommendation"],

            "route": main["route"],

            "segments": main["segments"],

            "unusual_segments": (
                main["unusual_segments"]
            ),

            "alternative_routes": alternatives,

            "recommended_route_number": (
                recommended["route_number"]
            ),

            "route_options": analyzed,

            "routes_received": len(route_list),

            "routes_analyzed": len(analyzed)

        })

    except Exception:

        app.logger.exception(
            "Unexpected journey-analysis error"
        )

        return error_response(
            "The server encountered an error while "
            "analysing this journey. Please try again "
            "later. If it continues, check the hosting logs.",
            500
        )


# ======================================================
# 13. RUN APPLICATION
# ======================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
