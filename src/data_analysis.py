
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load historical stock dataset
file_path = project_dir / "data" / "tcs_stock_data.csv"

data = pd.read_csv(
    file_path,
    index_col="Date",
    parse_dates=True
)

# 1. Display first five records
print("\nFIRST FIVE RECORDS")
print(data.head())

# 2. Dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# 3. Dataset information
print("\nDATASET INFORMATION")
data.info()

# 4. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# 5. Missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# 6. Duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

# 7. Plot closing prices
plt.figure(figsize=(12, 6))

plt.plot(data.index, data["Close"], label="TCS Closing Price")

plt.title("TCS Historical Closing Prices")
plt.xlabel("Date")
plt.ylabel("Closing Price (INR)")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
