# EcoPower AI ⚡

**Smart Household Energy Consumption Predictor**

EcoPower AI is a machine learning-powered web application that analyzes historical household electricity consumption patterns to predict daily energy usage and deliver actionable energy-saving recommendations.

## Features

- **Daily Energy Prediction:** Forecasts daily power consumption (kWh) using trained ML models.
- **Trend & Pattern Analysis:** Visualizes 7-day rolling averages and actual historical consumption trends.
- **Smart Recommendations:** Highlights anomalous spikes or efficient usage with dynamic suggestions.
- **Feature Importance Insights:** Displays key factors driving energy predictions.

## Project Structure

```
EcoPower_AI/
├── notebooks/
│   └── EcoPower_AI.ipynb    # Data exploration, preprocessing & model training
├── app.py                   # Streamlit dashboard application
├── requirements.txt         # Project dependencies
├── .gitignore               # Excludes large datasets, models & venv
└── README.md
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Angaragseal/EcoPower_AI.git
   cd EcoPower_AI
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
