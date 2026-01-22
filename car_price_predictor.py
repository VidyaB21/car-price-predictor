import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== CAR PRICE PREDICTOR (ML PROJECT) =====\n")


# STEP 1: LOAD DATASET (SAFE PATH)

BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "car_price_data.csv")

df = pd.read_csv(CSV_PATH)

print("Original Dataset:")
print(df.head())


# STEP 2: CLEAN MISSING VALUES

print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna()

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# STEP 3: ENCODE CATEGORICAL COLUMNS

categorical_cols = ["Brand", "FuelType", "Transmission"]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

print("\nDataset after encoding:")
print(df.head())


# STEP 4: SELECT FEATURES & TARGET

X = df.drop(columns=["Price"])
y = df["Price"]


# STEP 5: TRAIN–TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# STEP 6: TRAIN ML MODEL

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully")


# STEP 7: PREDICT ON TEST DATA

y_pred = model.predict(X_test)


# STEP 8: EVALUATION METRICS

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")


# STEP 9: PREDICT PRICE FOR A NEW CAR

# Example new car
new_car = pd.DataFrame({
    "Brand": ["Toyota"],
    "Year": [2021],
    "EngineSize": [2.0],
    "FuelType": ["Diesel"],
    "Transmission": ["Automatic"]
})

# Encode new car data
for col in categorical_cols:
    new_car[col] = encoders[col].transform(new_car[col])

predicted_price = model.predict(new_car)[0]

print("\nPredicted price for new car:")
print(f"₹ {predicted_price:,.2f}")


# STEP 10: EXPORT CLEANED DATASET

cleaned_path = os.path.join(BASE_DIR, "car_price_data_cleaned.csv")
df.to_csv(cleaned_path, index=False)

print("\nCleaned dataset exported as car_price_data_cleaned.csv")

print("\n===== END OF CAR PRICE PREDICTOR =====\n")


    