import streamlit as st
from src.model import load_artifact, predict_price

st.set_page_config(page_title="House Price Regression", page_icon="🏠")
st.title("🏠 House Price Prediction (Linear Regression)")

artifact = load_artifact()
if artifact:
    st.success("Loaded trained artifact (`house_price_model.joblib`) — R²: "
               f"{artifact['metrics']['r2']*100:.2f}%")
else:
    st.warning("Demo Mode: Training on-the-fly with synthetic Ames-schema data.")

sqft = st.slider("Above-Ground Living Area (sq ft)", 500, 4500, 1800, step=50)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3)
bathrooms = st.number_input("Full Bathrooms", min_value=1, max_value=4, value=2)

if st.button("Predict Sale Price"):
    price = predict_price(sqft, int(bedrooms), int(bathrooms), artifact)
    st.metric("Estimated Sale Price", f"${price:,.0f}")
