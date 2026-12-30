
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_dir / "data" / "tcs_stock_data.csv"
data = pd.read_csv(file_path, index_col="Date", parse_dates=True)

# Load trained model
model_path = project_dir / "models" / "stock_model.pkl"
model = joblib.load(model_path)

# Prepare input and target
features = ["Open", "High", "Low", "Close", "Volume"]

X = data[features].shift(1)
y = data["Close"]

X = X.iloc[1:]
y = y.iloc[1:]

# Chronological 80:20 split
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Linear Regression predictions
predictions = model.predict(X_test)

# Baseline: predict today's price as tomorrow's price
baseline_predictions = X_test["Close"].values

# Evaluate Linear Regression
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

# Evaluate baseline
baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

# Display evaluation
print("\nLINEAR REGRESSION RESULTS")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

print("\nBASELINE RESULTS")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))

# Compare both models
print("\nMODEL COMPARISON")

if mae < baseline_mae and rmse < baseline_rmse:
    print("Linear Regression performed better than baseline.")
elif mae > baseline_mae and rmse > baseline_rmse:
    print("Baseline performed better than Linear Regression.")
else:
    print("Mixed results: compare both MAE and RMSE.")

# Save prediction results
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Linear Regression": predictions,
    "Baseline Prediction": baseline_predictions
}, index=y_test.index)

results.to_csv(results_dir / "prediction_results.csv")

print("\nPrediction results saved successfully!")

# Plot actual vs predicted
plt.figure(figsize=(12, 6))

plt.plot(
    y_test.index,
    y_test.values,
    label="Actual Price"
)

plt.plot(
    y_test.index,
    predictions,
    label="Linear Regression"
)

plt.plot(
    y_test.index,
    baseline_predictions,
    label="Baseline",
    alpha=0.7
)

plt.title("TCS Actual vs Predicted Closing Prices")
plt.xlabel("Date")
plt.ylabel("Closing Price (INR)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save graph
plt.savefig(results_dir / "prediction_graph.png", dpi=300)

print("Prediction graph saved successfully!")

plt.show()

# Predict next trading day's closing price
latest_data = data[features].iloc[[-1]]

next_prediction = model.predict(latest_data)[0]

print("\nNEXT TRADING DAY PREDICTION")
print("Latest available date:", data.index[-1])
print("Estimated closing price: ₹", round(next_prediction, 2))
