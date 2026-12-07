import csv
import os
import serial
import joblib
import pandas as pd
from datetime import datetime

# ==========================================
# SETTINGS
# ==========================================

PORT = "COM7"          # Change if required
BAUD = 9600

MODEL_PATH = "models/best_aqi_model.pkl"

# ==========================================
# LOAD MODEL
# ==========================================

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]

# ==========================================
# AQI CATEGORY
# ==========================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "GOOD"

    elif aqi <= 100:
        return "SATISFACTORY"

    elif aqi <= 200:
        return "MODERATE"

    elif aqi <= 300:
        return "POOR"

    elif aqi <= 400:
        return "VERY POOR"

    else:
        return "SEVERE"

# ==========================================
# CSV
# ==========================================

os.makedirs("output", exist_ok=True)

csv_path = "output/live_readings.csv"

file_exists = os.path.exists(csv_path)

csv_file = open(csv_path, "a", newline="")

writer = csv.writer(csv_file)

if not file_exists:

    writer.writerow([
        "Timestamp",
        "MQ135",
        "Dust",
        "Predicted_AQI",
        "AQI_Category",
        "Status",
        "Latitude",
        "Longitude"
    ])

# ==========================================
# SERIAL CONNECTION
# ==========================================

print("=" * 60)
print("AIR QUALITY LIVE MONITOR")
print("=" * 60)

ser = serial.Serial(PORT, BAUD, timeout=2)

print("Connected Successfully")
print()

# ==========================================
# LIVE LOOP
# ==========================================

try:

    while True:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if line == "":
            continue

        parts = line.split(",")

        if len(parts) != 5:
            continue

        try:

            mq = float(parts[0])
            dust = float(parts[1])

            status = parts[2]

            latitude = parts[3]
            longitude = parts[4]

            input_data = pd.DataFrame(
                [[mq, dust]],
                columns=["MQ135", "Dust"]
            )

            predicted_aqi = float(
                model.predict(input_data)[0]
            )

            category = get_aqi_category(predicted_aqi)

            timestamp = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            print("=" * 55)

            print("Time        :", timestamp)
            print("MQ135       :", mq)
            print("Dust        :", dust)
            print("Status      :", status)

            print("AQI         :", round(predicted_aqi, 2))
            print("Category    :", category)

            print("Latitude    :", latitude)
            print("Longitude   :", longitude)

            writer.writerow([
                timestamp,
                mq,
                dust,
                round(predicted_aqi, 2),
                category,
                status,
                latitude,
                longitude
            ])

            csv_file.flush()

        except Exception as e:

            print("Error :", e)

except KeyboardInterrupt:

    print("\nMonitoring Stopped")

finally:

    ser.close()

    csv_file.close()