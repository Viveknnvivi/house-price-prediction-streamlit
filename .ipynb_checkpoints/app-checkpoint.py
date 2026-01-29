import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# LOAD MODEL
# ======================
model = joblib.load("house_model.pkl")

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ======================
# TITLE & INTRO
# ======================
st.title("🏠 House Price Prediction App")
st.write("Predict house prices using a Machine Learning model (Random Forest).")
st.caption("📌 Model trained on US housing data (Ames, Iowa)")

# ======================
# SIDEBAR INPUTS
# ======================
st.sidebar.header("🏗️ House Features")

currency = st.sidebar.radio(
    "Display Currency",
    ("USD ($)", "INR (₹)")
)

overall_qual = st.sidebar.slider("Overall Quality (1–10)", 1, 10, 5)
gr_liv_area = st.sidebar.number_input("Living Area (sqft)", 300, 6000, 1500)
garage_cars = st.sidebar.slider("Garage Cars", 0, 4, 2)
total_bsmt = st.sidebar.number_input("Basement Area (sqft)", 0, 4000, 800)
full_bath = st.sidebar.slider("Full Bathrooms", 0, 4, 2)
year_built = st.sidebar.number_input("Year Built", 1900, 2024, 2005)

# ======================
# HOUSE SUMMARY
# ======================
st.subheader("🏡 House Highlights")

col1, col2, col3 = st.columns(3)

col1.metric("Quality Level", f"{overall_qual} / 10")
col2.metric("Living Area", f"{gr_liv_area} sqft")
col3.metric("Estimated Age", f"{2024 - year_built} years")

col1.metric("Garage Capacity", f"{garage_cars} cars")
col2.metric("Basement", "Yes" if total_bsmt > 0 else "No")
col3.metric("Bathrooms", full_bath)


# ======================
# PREDICTION
# ======================


st.subheader("💰 Price Prediction")

if st.button("🔮 Predict House Price"):
    input_data = pd.DataFrame([[
        overall_qual,
        gr_liv_area,
        garage_cars,
        total_bsmt,
        full_bath,
        year_built
    ]], columns=[
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "TotalBsmtSF",
        "FullBath",
        "YearBuilt"
    ])

    prediction_usd = model.predict(input_data)[0]

    if currency == "USD ($)":
        st.success(f"🏷️ Estimated House Price: $ {int(prediction_usd):,}")
    else:
        usd_to_inr = 83
        price_inr = int(prediction_usd * usd_to_inr)
        st.success(f"🏷️ Estimated House Price: ₹ {price_inr:,}")

# ======================
# MODEL INSIGHTS
# ======================
st.divider()
st.subheader("📊 Model Insights")

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]

importances = model.feature_importances_

feature_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x="Importance", y="Feature", data=feature_df, ax=ax)
ax.set_title("Feature Importance")
ax.set_xlabel("Importance Score")
ax.set_ylabel("Feature")

st.pyplot(fig)

# ======================
# INPUT SUMMARY TABLE
# ======================
st.subheader("📋 Input Details")

input_summary = pd.DataFrame({
    "Feature": features,
    "Value": [
        overall_qual,
        gr_liv_area,
        garage_cars,
        total_bsmt,
        full_bath,
        year_built
    ]
})

st.dataframe(input_summary, use_container_width=True)

# ======================
# ABOUT SECTION
# ======================
st.divider()
st.subheader("ℹ️ About This App")

st.write("""
This application uses a **Random Forest Regression** model trained on historical housing
data to estimate house prices based on key features such as quality, size, and amenities.

The goal is to demonstrate an **end-to-end Machine Learning pipeline**:
data processing → model training → deployment using Streamlit.
""")

st.divider()
st.caption("👨‍💻 Project by Vivek | House Price Prediction using ML")

