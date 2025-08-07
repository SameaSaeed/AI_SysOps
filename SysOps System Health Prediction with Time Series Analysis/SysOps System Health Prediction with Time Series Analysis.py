# pip install pandas prophet matplotlib scikit-learn

import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt

# Simulating system logs with timestamps and system status (1 for up, 0 for down)
np.random.seed(42)

# Generate timestamps (1 entry per hour)
timestamps = pd.date_range(start="2023-01-01", periods=1000, freq='H')

# Simulate system status (1 = system up, 0 = system down) with some random failures
status = np.random.choice([0, 1], size=1000, p=[0.1, 0.9])  # 10% downtime, 90% uptime

# Create a DataFrame
df = pd.DataFrame({'timestamp': timestamps, 'status': status})

# Display the first few rows
print(df.head())

# Resample the data to daily frequency and calculate the daily downtime percentage
df['date'] = df['timestamp'].dt.date
daily_status = df.groupby('date')['status'].mean()  # Mean status represents the fraction of downtime

# Display the daily downtime percentage
print(daily_status.head())

# Prepare the data for Prophet
forecast_data = daily_status.reset_index()
forecast_data.columns = ['ds', 'y']

# Display the first few rows
print(forecast_data.head())

# Initialize the Prophet model
model = Prophet()

# Fit the model on the historical downtime data
model.fit(forecast_data)

# Create a dataframe with future dates for forecasting (e.g., next 30 days)
future = model.make_future_dataframe(forecast_data, periods=30)

# Make predictions
forecast = model.predict(future)

# Display the forecasted values
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

# Plot the forecast
model.plot(forecast)
plt.title('System Downtime Forecast')
plt.xlabel('Date')
plt.ylabel('Predicted Downtime Percentage')
plt.show()