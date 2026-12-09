import pandas as pd

# Load route ML predictions
df = pd.read_csv(
    "data/local_route_predictions.csv"
)


# Vehicle-specific weights
vehicle_rules = {

    "Bike": {
        "narrow": 0.5,
        "rough": 0.8,
        "high_speed": 0.2,
        "road_type": 0.3
    },

    "Car": {
        "narrow": 0.4,
        "rough": 0.5,
        "high_speed": 0.3,
        "road_type": 0.2
    },

    "Bus": {
        "narrow": 0.9,
        "rough": 0.7,
        "high_speed": 0.1,
        "road_type": 0.8
    },

    "Truck": {
        "narrow": 1.0,
        "rough": 0.8,
        "high_speed": 0.1,
        "road_type": 0.9
    }
}


def calculate_score(row, vehicle):

    rules = vehicle_rules[vehicle]

    score = 0

    # Narrow road
    if row["lanes"] <= 1:
        score += rules["narrow"]

    # Rough surface
    if row["surface"] in [
        "unpaved",
        "gravel",
        "ground",
        "dirt",
        "sett"
    ]:
        score += rules["rough"]

    # High speed
    if row["maxspeed"] >= 80:
        score += rules["high_speed"]

    # Difficult road type for large vehicles
    if vehicle in ["Bus", "Truck"]:

        if row["road_type"] in [
            "residential",
            "tertiary",
            "tertiary_link",
            "unclassified"
        ]:
            score += rules["road_type"]

    # ML anomaly
    if row["risk_level"] == "High":
        score += 0.5

    return round(score, 2)


vehicles = [
    "Bike",
    "Car",
    "Bus",
    "Truck"
]


# Calculate vehicle scores
for vehicle in vehicles:

    df[vehicle + "_score"] = df.apply(
        lambda row: calculate_score(
            row,
            vehicle
        ),
        axis=1
    )


# Find most difficult vehicle
def find_difficult_vehicle(row):

    scores = {
        vehicle: row[vehicle + "_score"]
        for vehicle in vehicles
    }

    return max(
        scores,
        key=scores.get
    )


df["most_difficult_vehicle"] = df.apply(
    find_difficult_vehicle,
    axis=1
)


# Save final result
df.to_csv(
    "data/final_vehicle_route_predictions.csv",
    index=False
)


# Display results
print("\n===================================")
print("VEHICLE-AWARE ROUTE ANALYSIS")
print("===================================")

print(
    "\nRoute roads:",
    len(df)
)


print("\nAverage vehicle difficulty:")

for vehicle in vehicles:

    average = df[
        vehicle + "_score"
    ].mean()

    print(
        vehicle,
        ":",
        round(average, 2)
    )


print("\nMost difficult vehicle:")

print(
    df[
        "most_difficult_vehicle"
    ].value_counts()
)


print("\n===================================")
print("HIGH DIFFICULTY SEGMENTS")
print("===================================")


for vehicle in vehicles:

    difficult = df[
        df[vehicle + "_score"] >= 1.0
    ]

    print(
        "\n",
        vehicle,
        ":",
        len(difficult),
        "difficult segments"
    )


print("\n===================================")
print("FINAL FILE CREATED")
print("===================================")

print(
    "data/final_vehicle_route_predictions.csv"
)