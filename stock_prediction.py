

# 1 Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2 Load Dataset
try:
    df = pd.read_csv("data/stock.csv")
except:
    df = pd.read_csv("stock.csv")

print("\n=== Dataset Head ===")
print(df.head())

print("\n=== Dataset Info ===")
print(df.info())

# 3 Data Preprocessing
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)
df.fillna(method='ffill', inplace=True)  # fill missing values

# Optional: Feature Engineering (example: add average price)
df['Average'] = (df['High'] + df['Low']) / 2

# 4 Define Features and Target
X = df[['Open', 'High', 'Low', 'Volume', 'Average']]
y = df['Close']

# 5 Train-Test Split (Time Series: no shuffle)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 6 Model Training — Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 7 Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== Model Evaluation ===")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# 8 Plot Predictions vs Actual
plt.figure(figsize=(12,6))
plt.plot(df['Date'][-len(y_test):], y_test, label='Actual Close', color='blue')
plt.plot(df['Date'][-len(y_test):], y_pred, label='Predicted Close', color='red')
plt.title("Stock Price Prediction")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.legend()
plt.tight_layout()
plt.show()

# 9 Insights Summary
print("\n✅ Observation: Linear Regression predicts trend of stock prices.")
print("✅ Model performance can be improved with advanced models like LSTM or Random Forest Regression.")
print("✅ Features contributing: Open, High, Low, Volume, Average Price")
