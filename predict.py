from pathlib import Path
import joblib
import pandas as pd

# ==========================================
# MODEL PATH
# ==========================================

MODEL_PATH = Path("models/best_aqi_model.pkl")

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
# MAIN PROGRAM
# ==========================================

def main():

    if not MODEL_PATH.exists():
        print("Model not found!")
        print("Run training.py first.")
        return

    model_package = joblib.load(MODEL_PATH)

    model = model_package["model"]

    print("=" * 55)
    print("AIR QUALITY PREDICTION")
    print("=" * 55)

    while True:

        try:

            mq = float(input("\nEnter MQ135 Value : "))
            dust = float(input("Enter Dust Value  : "))

            input_data = pd.DataFrame(
                [[mq, dust]],
                columns=["MQ135", "Dust"]
            )

            predicted_aqi = float(
                model.predict(input_data)[0]
            )

            category = get_aqi_category(predicted_aqi)

            print("\n" + "=" * 55)
            print("PREDICTION RESULT")
            print("=" * 55)

            print(f"MQ135          : {mq}")
            print(f"Dust           : {dust}")
            print(f"Predicted AQI  : {predicted_aqi:.2f}")
            print(f"AQI Category   : {category}")

            choice = input("\nPredict Again? (Y/N): ").upper()

            if choice != "Y":
                print("\nProgram Closed.")
                break

        except ValueError:
            print("Please enter numeric values only.")

        except Exception as error:
            print("Error:", error)

if __name__ == "__main__":
    main()