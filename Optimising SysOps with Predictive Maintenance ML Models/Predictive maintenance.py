# pip install scikit-learn pandas numpy matplotlib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Simulating component failure data
np.random.seed(42)

data = {
    'usage_hours': np.random.randint(500, 5000, size=1000),
    'operating_temperature': np.random.uniform(20, 80, size=1000),  # in Celsius
    'last_maintenance': np.random.randint(100, 1000, size=1000),  # hours since last maintenance
    'failure_status': np.random.choice([0, 1], size=1000, p=[0.8, 0.2])  # 80% no failure, 20% failure
}

df = pd.DataFrame(data)

# Display the first few rows of the data
print(df.head())

# Split the data into features (X) and target (y)
X = df[['usage_hours', 'operating_temperature', 'last_maintenance']]
y = df['failure_status']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Display the shape of training and testing sets
print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Initialize the Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Plot the confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

# Simulate new component data
new_component_data = np.array([[3500, 70, 300]])  # Example data: [usage_hours, operating_temperature, last_maintenance]

# Predict the failure probability
failure_probability = model.predict_proba(new_component_data)[0][1]
print(f"Predicted failure probability: {failure_probability:.2f}")

# If the failure probability exceeds a threshold (e.g., 70%), trigger maintenance
if failure_probability > 0.7:
    print("Component likely to fail. Initiating proactive maintenance.")
else:
    print("Component is operating normally.")