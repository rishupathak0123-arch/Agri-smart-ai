
def generate_advice(rainfall, temperature, soil_ph,
                    soil_moisture, fertilizer, crop, predicted_yield):

    advice = []

    # Rainfall advice
    if rainfall < 500:
        advice.append("Low rainfall: Consider suitable irrigation.")
    elif rainfall > 1200:
        advice.append("High rainfall: Ensure proper field drainage.")
    else:
        advice.append("Rainfall level is within the selected range.")

    # Soil pH advice
    if soil_ph < 5.5:
        advice.append("Soil is acidic. Consider a soil test before treatment.")
    elif soil_ph > 7.5:
        advice.append("Soil is alkaline. Consider a soil test before treatment.")
    else:
        advice.append("Soil pH is within a commonly suitable range.")

    # Soil moisture advice
    if soil_moisture < 30:
        advice.append("Soil moisture is low. Check irrigation requirements.")
    elif soil_moisture > 70:
        advice.append("Soil moisture is high. Check drainage.")
    else:
        advice.append("Soil moisture is in the selected range.")

    # Temperature advice
    if temperature > 35:
        advice.append("High temperature: Monitor heat stress in crops.")
    elif temperature < 10:
        advice.append("Low temperature: Monitor cold stress in crops.")

    # Yield information
    advice.append(
        f"Predicted yield for {crop}: {predicted_yield}"
    )

    return advice



from ai_advisor import generate_advice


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
