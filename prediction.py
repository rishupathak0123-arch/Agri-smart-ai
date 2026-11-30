
import joblib
import pandas as pd
from ai_advisor import generate_advice

# Load trained model
model = joblib.load("models/best_model.pkl")


def predict_yield(rainfall, temperature, soil_ph,
                  soil_moisture, fertilizer, crop):

    input_data = pd.DataFrame([{
        "Rainfall": rainfall,
        "Temperature": temperature,
        "Soil_pH": soil_ph,
        "Soil_Moisture": soil_moisture,
        "Fertilizer": fertilizer,
        "Crop": crop
    }])

    prediction = model.predict(input_data)

    return round(float(prediction[0]), 2)


def get_crop_analysis(rainfall, temperature, soil_ph,
                      soil_moisture, fertilizer, crop):

    predicted_yield = predict_yield(
        rainfall, temperature, soil_ph,
        soil_moisture, fertilizer, crop
    )

    advice = generate_advice(
        rainfall, temperature, soil_ph,
        soil_moisture, fertilizer, crop,
        predicted_yield
    )

    return predicted_yield, advice
