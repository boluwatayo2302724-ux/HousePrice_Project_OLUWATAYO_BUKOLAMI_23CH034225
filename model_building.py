import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from sklearn.datasets import fetch_openml

data = fetch_openml(name="house_prices", as_frame=True)

# Load dataset from scikit-learn (OpenML)
data = fetch_openml(name="house_prices", as_frame=True)

df = data.frame

# Select allowed features
features = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "YearBuilt"
]

X = df[features]
y = df["SalePrice"]

# Convert target to numeric
y = pd.to_numeric(y)

# Handle missing values
X = X.fillna(X.median())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R²:", r2)

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "house_price_model.pkl")

print("Model saved successfully!")
