import streamlit as st
import pandas as pd
import pickle

# ----------------------------------
# Load saved objects
# ----------------------------------
with open("laptop_price_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model_features.pkl", "rb") as f:
    model_features = pickle.load(f)

# ----------------------------------
# Load data (only to populate dropdowns)
# ----------------------------------
df = pd.read_csv("Laptop_price.csv")

# Same preprocessing as training
df["CPU"] = df["CPU"].apply(lambda x: " ".join(str(x).split()[:2]))
df["processor"] = df["processor"].apply(lambda x: " ".join(str(x).split()[:2]))
df["GPU"] = df["GPU"].apply(lambda x: " ".join(str(x).split()[:2]))

df["Ram"] = df["Ram"].str.replace("GB", "", regex=False).astype(int)
df["ROM"] = df["ROM"].str.replace("TB", "000", regex=False).str.replace("GB", "", regex=False).astype(int)
df["spec_rating"] = df["spec_rating"].astype(int)

# ----------------------------------
# Streamlit UI
# ----------------------------------
st.set_page_config(page_title="Laptop Price Predictor", layout="centered")
st.title("💻 Laptop Price Prediction App")
st.write("Enter laptop specifications to predict the price")

# ----------------------------------
# USER INPUTS
# ----------------------------------
st.subheader("🔢 Numerical Specifications")

spec_rating = st.number_input("Spec Rating", min_value=0, max_value=100, value=70)
ram = st.number_input("RAM (GB)", min_value=2, max_value=128, step=2, value=8)
rom = st.number_input("Storage (GB)", min_value=128, max_value=4096, step=128, value=512)
display_size = st.number_input("Display Size (inches)", value=15.6)
resolution_width = st.number_input("Resolution Width", value=1920)
resolution_height = st.number_input("Resolution Height", value=1080)
warranty = st.number_input("Warranty (Years)", min_value=0, max_value=5, value=1)

st.subheader("📂 Categorical Specifications")

brand = st.selectbox("Brand", sorted(df["brand"].dropna().unique()))
processor = st.selectbox("Processor", sorted(df["processor"].dropna().unique()))
cpu = st.selectbox("CPU", sorted(df["CPU"].dropna().unique()))
ram_type = st.selectbox("RAM Type", sorted(df["Ram_type"].dropna().unique()))
rom_type = st.selectbox("Storage Type", sorted(df["ROM_type"].dropna().unique()))
gpu = st.selectbox("GPU", sorted(df["GPU"].dropna().unique()))
os = st.selectbox("Operating System", sorted(df["OS"].dropna().unique()))

# ----------------------------------
# Prediction button
# ----------------------------------
if st.button("💰 Predict Price"):
    input_dict = {
        "spec_rating": spec_rating,
        "Ram": ram,
        "ROM": rom,
        "display_size": display_size,
        "resolution_width": resolution_width,
        "resolution_height": resolution_height,
        "warranty": warranty,
        "brand": brand,
        "processor": processor,
        "CPU": cpu,
        "Ram_type": ram_type,
        "ROM_type": rom_type,
        "GPU": gpu,
        "OS": os
    }

    input_df = pd.DataFrame([input_dict])

    # One-hot encode
    input_df = pd.get_dummies(input_df)

    # Align columns with training
    input_df = input_df.reindex(columns=model_features, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    predicted_price = model.predict(input_scaled)[0]

    st.success(f"💸 Estimated Laptop Price: ₹ {int(predicted_price):,}")

# ----------------------------------
# Footer
# ----------------------------------
st.markdown("---")
st.caption("Built using Machine Learning & Streamlit")
