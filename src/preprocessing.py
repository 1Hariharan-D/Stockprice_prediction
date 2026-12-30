
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_dir / "data" / "tcs_stock_data.csv"
data = pd.read_csv(file_path, index_col="Date", parse_dates=True)

# Select input features
features = ["Open", "High", "Low", "Close", "Volume"]

# Previous trading day's information
X = data[features].shift(1)

# Current trading day's closing price
y = data["Close"]

# Remove first row because it has no previous trading day
X = X.iloc[1:]
y = y.iloc[1:]

# Split chronologically into training and testing
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Data preprocessing completed!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nInput sample:")
print(X_train.head())

print("\nTarget sample:")
print(y_train.head())
