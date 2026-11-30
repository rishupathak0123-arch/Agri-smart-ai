
import streamlit as st
import pandas as pd
from prediction import get_crop_analysis
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from io import BytesIO


def create_pdf_report(crop, predicted_yield, advice,
                      rainfall, temperature, soil_ph,
                      soil_moisture, fertilizer):

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4
    y = height - 60

    pdf.setTitle("AgriSmart AI Crop Report")

    pdf.setFont("Helvetica-Bold", 20)
    pdf.setFillColor(colors.darkgreen)
    pdf.drawString(50, y, "AgriSmart AI - Crop Report")

    y -= 45
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Prediction Details")

    y -= 30
    pdf.setFont("Helvetica", 11)

    details = [
        f"Crop: {crop}",
        f"Predicted Yield: {predicted_yield}",
        f"Rainfall: {rainfall} mm",
        f"Temperature: {temperature} C",
        f"Soil pH: {soil_ph}",
        f"Soil Moisture: {soil_moisture}",
        f"Fertilizer: {fertilizer}"
    ]

    for item in details:
        pdf.drawString(60, y, item)
        y -= 22

    y -= 15
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Farming Advisory")

    y -= 28
    pdf.setFont("Helvetica", 10)

    for item in advice:
        if y < 70:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 10)

        pdf.drawString(60, y, "- " + str(item)[:100])
        y -= 22

    pdf.save()
    buffer.seek(0)

    return buffer.getvalue()


st.set_page_config(
    page_title="AgriSmart AI",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f5f8f4;
}
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #176b3a;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


st.sidebar.title("🌱 AgriSmart AI")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Crop Analytics", "About Project"]
)


if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Crop Yield Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning based crop prediction and farming advisory</div>',
        unsafe_allow_html=True
    )

    st.divider()
    st.subheader("🌾 Enter Farm Details")

    col1, col2 = st.columns(2)

    with col1:
        crop = st.selectbox(
            "Select Crop",
            ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"]
        )

        rainfall = st.number_input(
            "Rainfall (mm)", min_value=0.0, value=800.0
        )

        temperature = st.number_input(
            "Temperature (°C)", value=28.0
        )

    with col2:
        soil_ph = st.number_input(
            "Soil pH", min_value=0.0, max_value=14.0, value=6.5
        )

        soil_moisture = st.number_input(
            "Soil Moisture", min_value=0.0, value=40.0
        )

        fertilizer = st.number_input(
            "Fertilizer", min_value=0.0, value=100.0
        )

    if st.button("🔍 Predict Crop Yield", type="primary"):

        try:
            predicted_yield, advice = get_crop_analysis(
                rainfall,
                temperature,
                soil_ph,
                soil_moisture,
                fertilizer,
                crop
            )

            st.divider()
            st.subheader("📊 Prediction Results")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric("Selected Crop", crop)

            with metric2:
                st.metric("Predicted Yield", predicted_yield)

            st.subheader("🤖 AI Farming Advisory")

            for item in advice:
                st.success(item)

            pdf_file = create_pdf_report(
                crop,
                predicted_yield,
                advice,
                rainfall,
                temperature,
                soil_ph,
                soil_moisture,
                fertilizer
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_file,
                file_name="AgriSmart_Crop_Report.pdf",
                mime="application/pdf"
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")


elif page == "Crop Analytics":

    st.title("📊 Crop Analytics Dashboard")
    st.write("Explore crop yield dataset and visualizations.")

    try:
        df = pd.read_csv("data/cleaned_crop_yield.csv")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", len(df))

        with col2:
            st.metric("Total Crops", df["Crop"].nunique())

        with col3:
            st.metric("Average Yield", round(df["Yield"].mean(), 2))

        st.divider()

        st.subheader("🌾 Average Yield by Crop")

        crop_yield = df.groupby("Crop")["Yield"].mean().sort_values(
            ascending=False
        )

        st.bar_chart(crop_yield)

        st.subheader("🌧️ Rainfall vs Crop Yield")

        st.scatter_chart(
            df,
            x="Rainfall",
            y="Yield",
            color="Crop"
        )

        st.subheader("📋 Dataset Preview")

        st.dataframe(df.head(20), width="stretch")

    except Exception as e:
        st.error(f"Analytics Error: {e}")


elif page == "About Project":

    st.title("🌱 About AgriSmart AI")

    st.write("""
    AgriSmart AI is a Crop Yield Prediction project
    built using Python, Machine Learning and Streamlit.

    **Technologies Used:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest and other ML algorithms
    - Streamlit
    - ReportLab for PDF reports

    **Main Features:**
    - Crop yield prediction
    - Soil and weather analysis
    - Farming recommendations
    - Model comparison
    - Crop analytics dashboard
    - Downloadable PDF report
    """)
