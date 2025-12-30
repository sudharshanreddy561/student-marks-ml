import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("students.csv")

X = data[["hours_studied"]]   # Feature
y = data["marks"]             # Target

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", round(mae, 2))

# Predict for new data
hours = 6
predicted_marks = model.predict([[hours]])
print(f"Predicted marks for {hours} hours study: {predicted_marks[0]:.2f}")
