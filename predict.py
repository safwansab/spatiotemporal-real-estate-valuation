import joblib
import pandas as pd

model = joblib.load("house_price_model.pkl")

sample_data = pd.DataFrame([{
    "MedInc": 3.7,
    "HouseAge": 19.0,
    "AveRooms": 6.0,
    "AveBedrms": 3.0,
    "Population": 2500.0,
    "AveOccup": 4.0,
    "Latitude": 34.05,
    "Longitude": -188.24
}])

predicted_price = model.predict(sample_data)[0]
print(f"Predicted House Value: ${predicted_price * 100000:,.2f}")

predicted_price = model.predict(sample_data)[0]
actual_value = predicted_price *100000

if actual_value < 200000:
    print("Price Category: LOW")
elif actual_value < 350000:
    print("Price Category: MEDIUM")
else:
    print("Price Category: HIGH")