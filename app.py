import streamlit as st
import pandas as pd
from src.pipeline.predict_pipeline import PredictPipeline

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Food Waste Prediction",
    layout="wide"
)

# ---------------- CSS ----------------

st.markdown("""
<style>

.stApp{
    background-color:#f8fafc;
    font-family:Arial, sans-serif;
}

h1, h2, h3{
    color:#1e293b !important;
}

label{
    color:#1e293b !important;
    font-weight:600;
}

.card{
    background:white;
    padding:20px;
    border-radius:12px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.08);
    text-align:center;
}

.card-title{
    font-size:15px;
    color:#64748b;
}

.card-value{
    font-size:28px;
    font-weight:bold;
    color:#1e293b;
}

.stButton>button{
    background:#2563eb;
    color:white;
    border:none;
    padding:10px 20px;
    border-radius:8px;
    font-weight:600;
    width:100%;
}

.stButton>button:hover{
    background:#1d4ed8;
}

.result-card{
    background:#d1fae5;
    border-left:6px solid #10b981;
    padding:20px;
    border-radius:10px;
    margin-top:20px;
}

.result-card h3{
    margin:0;
    color:#065f46;
}

.result-card p{
    font-size:30px;
    font-weight:bold;
    color:#065f46;
    margin-top:10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("Food Waste Prediction System")

# ---------------- LOAD DATASET ----------------

df = pd.read_csv(
    "notebook/data/food_wastage_data.csv"
)

# ---------------- DATASET OVERVIEW ----------------

st.subheader("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="card">
        <p class="card-title">Total Records</p>
        <p class="card-value">{df.shape[0]}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="card">
        <p class="card-title">Total Features</p>
        <p class="card-value">{df.shape[1]}</p>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="card">
        <p class="card-title">Model Used</p>
        <p class="card-value">Random Forest</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- DATASET PREVIEW ----------------

st.subheader("🔎 Dataset Preview")

st.dataframe(
    df.head(),
    use_container_width=True
)

# ---------------- PREDICTION SECTION ----------------

st.subheader("🎯 Predict Food Waste")

predictor = PredictPipeline()

col1, col2 = st.columns(2)

with col1:

    food_type = st.selectbox(
        "Type of Food",
        sorted(df["Type of Food"].unique())
    )

    event_type = st.selectbox(
        "Event Type",
        sorted(df["Event Type"].unique())
    )

with col2:

    food_quantity = st.slider(
        "Quantity of Food Prepared (kg)",
        10,
        500,
        100
    )

    season = st.selectbox(
        "Season",
        sorted(df["Seasonality"].unique())
    )

# ---------------- PREDICTION ----------------

if st.button("Predict Food Waste"):

    try:

        features = {
    "Type of Food": food_type,
    "Quantity of Food": food_quantity,
    "Event Type": event_type,
    "Seasonality": season
}

        prediction = predictor.predict(features)

        st.markdown(f"""
        <div class="result-card">
            <h3>Estimated Food Waste</h3>
            <p>{prediction:.2f} kg</p>
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:

        st.error(f"Error: {e}")