
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_dir / "data" / "tcs_stock_data.csv"
data = pd.read_csv(file_path, index_col="Date", parse_dates=True)

# Prepare input and target
features = ["Open", "High", "Low", "Close", "Volume"]

X = data[features].shift(1)
y = data["Close"]

X = X.iloc[1:]
y = y.iloc[1:]

# Chronological train-test split
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model training completed successfully!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Save trained model
models_dir = project_dir / "models"
models_dir.mkdir(exist_ok=True)

model_path = models_dir / "stock_model.pkl"

joblib.dump(model, model_path)

print("Model saved successfully!")
