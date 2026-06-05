from flask import Flask, request, jsonify
from flask_cors import CORS

import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)
CORS(app)

# =========================
# LOAD MODEL FILES
# =========================

model = joblib.load("model.pkl")

# OPTIONAL
try:
    classifier = joblib.load("classifier.pkl")
except:
    classifier = None

# =========================
# USD -> BDT
# =========================

USD_TO_BDT = 118.50

# =========================
# TRAINING FEATURE ORDER
# =========================

MODEL_FEATURES = [
    "Brand",
    "Model_Year",
    "Engine_Size",
    "Fuel_Type",
    "Transmission",
    "Mileage",
    "Doors",
    "Owner_Count",
    "Horsepower",
    "Car_Age",
    "Usage_Intensity"
]

# =========================
# PREDICT ROUTE
# =========================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        # =========================
        # RAW INPUT
        # =========================

        brand = str(data["Brand"])

        model_year = int(data["Model_Year"])

        engine_size = float(data["Engine_Size"])

        fuel_type = str(data["Fuel_Type"])

        transmission = str(data["Transmission"])

        mileage = int(data["Mileage"])

        doors = int(data["Doors"])

        owner_count = int(data["Owner_Count"])

        horsepower = int(data["Horsepower"])

        # =========================
        # FEATURE ENGINEERING
        # =========================

        car_age = 2026 - model_year

        usage_intensity = mileage / (car_age + 1)

        # =========================
        # IMPORTANT:
        # REMOVE Engine_Efficiency
        # =========================
        # Your model expects 11 features
        # NOT 12
        # So DO NOT send:
        # horsepower / engine_size

        # =========================
        # CREATE DATAFRAME
        # =========================

        input_df = pd.DataFrame([{

            "Brand": brand,

            "Model_Year": model_year,

            "Engine_Size": engine_size,

            "Fuel_Type": fuel_type,

            "Transmission": transmission,

            "Mileage": mileage,

            "Doors": doors,

            "Owner_Count": owner_count,

            "Horsepower": horsepower,

            "Car_Age": car_age,

            "Usage_Intensity": usage_intensity

        }])

        # =========================
        # CATEGORY TYPES
        # =========================

        categorical_cols = [
            "Brand",
            "Fuel_Type",
            "Transmission"
        ]

        for col in categorical_cols:
            input_df[col] = input_df[col].astype("category")

        # =========================
        # DEBUG
        # =========================

        print("\n===== FINAL MODEL INPUT =====")
        print(input_df)
        print("\nShape:", input_df.shape)

        # =========================
        # PREDICT
        # =========================

        prediction_log = model.predict(input_df)[0]

        predicted_price = np.expm1(prediction_log)

        predicted_price_bdt = predicted_price * USD_TO_BDT

        # =========================
        # MARKET TIER
        # =========================

        if predicted_price < 20000:
            market_tier = "Budget Tier"

        elif predicted_price < 50000:
            market_tier = "Standard Tier"

        else:
            market_tier = "Luxury Tier"

        # =========================
        # RESPONSE
        # =========================

        return jsonify({

            "price_usd": f"{predicted_price:,.2f}",

            "price_bdt": f"{predicted_price_bdt:,.2f}",

            "market_tier": market_tier

        })

    except Exception as e:

        print("ERROR:", str(e))

        return jsonify({
            "error": str(e)
        })

# =========================
# MAIN
# =========================

if __name__ == "__main__":
    app.run(debug=True)