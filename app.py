import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoPower AI",
    page_icon="⚡",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "models/energy_model.pkl"

model = joblib.load(MODEL_PATH)


# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = "data/processed/daily_energy.csv"

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")


# ============================================================
# CREATE FEATURES
# ============================================================

df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

df["Previous_Day_Energy"] = (
    df["Daily_Energy_kWh"].shift(1)
)

df["Rolling_7_Day_Average"] = (
    df["Daily_Energy_kWh"]
    .shift(1)
    .rolling(7)
    .mean()
)

df = df.dropna().copy()


# ============================================================
# HEADER
# ============================================================

st.title("⚡ EcoPower AI")

st.subheader(
    "Smart Household Energy Consumption Predictor"
)

st.write(
    """
    EcoPower AI uses historical household electricity consumption
    patterns to predict upcoming daily energy usage and provide
    simple energy-saving recommendations.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Prediction Settings")

selected_date = st.sidebar.date_input(
    "Select Prediction Date",
    value=df["Date"].max().date()
)

selected_date = pd.Timestamp(selected_date)


# ============================================================
# FIND DATA FOR SELECTED DATE
# ============================================================

selected_row = df[
    df["Date"] == selected_date
]


if len(selected_row) == 0:

    st.warning(
        "No data is available for this date."
    )

    st.stop()


# ============================================================
# PREPARE FEATURES
# ============================================================

features = [
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Previous_Day_Energy",
    "Rolling_7_Day_Average"
]


X_selected = selected_row[features]


# ============================================================
# MAKE PREDICTION
# ============================================================

prediction = model.predict(
    X_selected
)[0]


previous_energy = selected_row[
    "Previous_Day_Energy"
].iloc[0]


rolling_average = selected_row[
    "Rolling_7_Day_Average"
].iloc[0]


# ============================================================
# TOP METRICS
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Predicted Energy",
        f"{prediction:.2f} kWh"
    )


with col2:

    st.metric(
        "Previous Day",
        f"{previous_energy:.2f} kWh"
    )


with col3:

    st.metric(
        "7-Day Average",
        f"{rolling_average:.2f} kWh"
    )


# ============================================================
# ENERGY COMPARISON
# ============================================================

st.divider()

st.header("📊 Energy Consumption Analysis")


if prediction > rolling_average * 1.10:

    st.warning(
        "⚠️ Predicted consumption is significantly "
        "higher than the recent 7-day average."
    )

elif prediction < rolling_average * 0.90:

    st.success(
        "✅ Predicted consumption is lower than "
        "the recent 7-day average."
    )

else:

    st.info(
        "ℹ️ Predicted consumption is close to "
        "the recent 7-day average."
    )


# ============================================================
# CONSUMPTION TREND
# ============================================================

st.subheader("Recent Energy Consumption")

recent_data = df.tail(90)


fig, ax = plt.subplots(
    figsize=(12, 5)
)

ax.plot(
    recent_data["Date"],
    recent_data["Daily_Energy_kWh"],
    label="Actual Consumption"
)

ax.plot(
    recent_data["Date"],
    recent_data["Rolling_7_Day_Average"],
    label="7-Day Average"
)

ax.set_xlabel("Date")

ax.set_ylabel(
    "Energy Consumption (kWh)"
)

ax.set_title(
    "Household Energy Consumption Trend"
)

ax.legend()

plt.xticks(rotation=45)

plt.tight_layout()

st.pyplot(fig)


# ============================================================
# AI RECOMMENDATION
# ============================================================

st.divider()

st.header("💡 EcoPower AI Recommendation")


difference = (
    prediction - rolling_average
)


percentage_difference = (
    difference / rolling_average
) * 100


if percentage_difference > 10:

    st.error(
        f"""
        Your predicted energy consumption is approximately
        {percentage_difference:.1f}% higher than your recent
        7-day average.

        Consider reducing unnecessary electricity usage,
        especially during periods of high consumption.
        """
    )

elif percentage_difference < -10:

    st.success(
        f"""
        Your predicted energy consumption is approximately
        {abs(percentage_difference):.1f}% lower than your
        recent 7-day average.

        Your recent consumption pattern indicates relatively
        efficient energy usage.
        """
    )

else:

    st.info(
        f"""
        Your predicted energy consumption is close to your
        recent 7-day average.

        Maintaining your current consumption pattern should
        keep usage relatively stable.
        """
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

st.divider()

st.header("🔍 Prediction Factors")


importance_path = (
    "outputs/feature_importance.csv"
)


importance_df = pd.read_csv(
    importance_path
)


fig2, ax2 = plt.subplots(
    figsize=(10, 5)
)


ax2.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)


ax2.set_xlabel(
    "Importance"
)


ax2.set_ylabel(
    "Feature"
)


ax2.set_title(
    "Factors Influencing Energy Prediction"
)


ax2.invert_yaxis()


plt.tight_layout()


st.pyplot(fig2)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EcoPower AI | Machine Learning Energy Prediction System"
)