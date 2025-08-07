import pandas as pd
import numpy as np
from prophet import Prophet

# Simulate historical system alert data (timestamp, alert_count)
np.random.seed(42)
date_rng = pd.date_range(start='2022-01-01', end='2023-01-01', freq='D')
alert_counts = np.random.poisson(5, size=(len(date_rng)))

# Create a DataFrame
df = pd.DataFrame(date_rng, columns=['ds'])  # 'ds' is required by Prophet for datetime column
df['y'] = alert_counts  # 'y' is the column Prophet uses for the target variable

# Display the first few rows of the dataset
print(df.head())

import matplotlib.pyplot as plt

# Plot the historical data
plt.figure(figsize=(10,6))
plt.plot(df['ds'], df['y'], label='System Alerts')
plt.xlabel('Date')
plt.ylabel('Number of Alerts')
plt.title('Historical System Alerts')
plt.legend()
plt.grid(True)
plt.show()

# Initialize the Prophet model
model = Prophet(daily_seasonality=True)

# Fit the model on the historical data
model.fit(df)

# Make a dataframe for future predictions (let's predict for the next 30 days)
future = model.make_future_dataframe(df, periods=30)

# Generate the forecast
forecast = model.predict(future)

# Display the forecast data
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail()

# Plot the forecast
model.plot(forecast)
plt.title('Forecast of System Alerts')
plt.show()

# Plot the forecast components (trend, seasonality, etc.)
model.plot_components(forecast)
plt.show()