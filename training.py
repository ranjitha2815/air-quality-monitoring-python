from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ======================================================
# PATHS
# ======================================================

DATASET_PATH = Path("dataset/mq135_dust_dataset.csv")

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "best_aqi_model.pkl"

# ======================================================
# DATASET COLUMNS
# ======================================================

FEATURES = [
    "MQ135",
    "Dust"
]

TARGET = "AQI"

# ======================================================
# LOAD DATASET
# ======================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

dataset = pd.read_csv(DATASET_PATH)

print(dataset.head())

X = dataset[FEATURES]
y = dataset[TARGET]

# ======================================================
# TRAIN TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ======================================================
# MODELS
# ======================================================

models = {

    "Linear Regression":

    Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LinearRegression())
    ]),

    "Decision Tree":

    Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(
            random_state=42,
            max_depth=10
        ))
    ]),

    "Random Forest":

    Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ))
    ])

}

# ======================================================
# TRAINING
# ======================================================

best_model = None
best_model_name = ""
best_r2 = -100

print("\n")
print("=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    mae = mean_absolute_error(y_test, prediction)
    rmse = mean_squared_error(y_test, prediction) ** 0.5
    r2 = r2_score(y_test, prediction)

    print("MAE  :", round(mae,2))
    print("RMSE :", round(rmse,2))
    print("R2   :", round(r2,4))

    if r2 > best_r2:

        best_r2 = r2
        best_model = model
        best_model_name = name

# ======================================================
# SAVE MODEL
# ======================================================

MODEL_DIR.mkdir(exist_ok=True)

model_package = {

    "model": best_model,
    "model_name": best_model_name,
    "features": FEATURES

}

joblib.dump(model_package, MODEL_PATH)

# ======================================================
# SAMPLE PREDICTION
# ======================================================

sample = X_test.iloc[[0]]

predicted_aqi = float(best_model.predict(sample)[0])

print("\n")
print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Model Name :", best_model_name)
print("R2 Score   :", round(best_r2,4))

print("\nSample Input")
print(sample)

print("\nPredicted AQI :", round(predicted_aqi,2))

if predicted_aqi <= 50:
    category = "GOOD"

elif predicted_aqi <= 100:
    category = "SATISFACTORY"

elif predicted_aqi <= 200:
    category = "MODERATE"

elif predicted_aqi <= 300:
    category = "POOR"

elif predicted_aqi <= 400:
    category = "VERY POOR"

else:
    category = "SEVERE"

print("AQI Category :", category)

print("\n")
print("=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("Saved At :", MODEL_PATH.resolve())