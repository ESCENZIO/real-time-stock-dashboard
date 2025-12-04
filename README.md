Real-Time Stock Analysis Dashboard

A simple, interactive Streamlit dashboard that analyzes 5 years of NSE stock performance. It includes automated data cleaning, trend analysis, and a Random Forest model that forecasts short-term price movements. The tool also offers clean visualizations to help users understand stock behavior quickly.

Key Features

Automated Data Pipeline: Fetches historical NSE data, cleans it, and prepares it for analysis.

Price Forecasting: Uses a Random Forest model to predict 30-day stock trends.

Interactive Charts: OHLC candlesticks, returns, volatility, moving averages, and forecast overlays.

Easy to Use: Simple ticker input and responsive UI with real-time updates.

Tech Stack

Python, Streamlit

Pandas, NumPy

Scikit-learn (Random Forest)

Plotly, Matplotlib

Project Structure
app.py
requirements.txt
.gitignore
README.md

How to Run

Clone the Repo

git clone https://github.com/<your-username>/<repo>.git
cd <repo>


Install Dependencies

pip install -r requirements.txt


Start the App

streamlit run app.py


Open in your browser:

http://localhost:8501

Future Improvements

Deploy online (Streamlit Cloud / HuggingFace)

Add ARIMA/LSTM models

Add portfolio-level analytics

Include global market support

Add sentiment analysis from news/social media

Purpose

This project was built to practice real-world data analysis, time-series modelling, machine learning, and dashboard development. It showcases practical, end-to-end work suitable for data analytics and data science roles.