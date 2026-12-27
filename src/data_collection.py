import yfinance as yf
import pandas as pd

# Select TCS stock
stock = yf.Ticker("TCS.NS")

# Download historical data
data = stock.history(
    period="5y",
    auto_adjust=False
)

# Display the dataset
print(data.head())

# Save dataset
data.to_csv("data/tcs_stock_data.csv")

print("Stock data collected successfully!")