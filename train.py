import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Set random seed for reproducibility
np.random.seed(42)

# Define 2026 property rates for Lucknow localities (per sqft)
locality_rates = {
    'Hazratganj': 9500,
    'Mahanagar': 8800,
    'Gomti Nagar': 8000,
    'Gomti Nagar Ext.': 7500,
    'Aliganj': 7200,
    'Shaheed Path': 7000,
    'Vrindavan Yojna': 6600,
    'Chowk': 6500,
    'Indira Nagar': 6000,
    'Jankipuram': 5400,
    'Alambagh': 5200,
    'Telibagh': 5000,
    'Rajajipuram': 4800
}

def generate_random_property():
    locality = np.random.choice(list(locality_rates.keys()))
    
    # Choose category for realistic combinations of size, bedrooms, and bathrooms
    category = np.random.choice(['1BHK', '2BHK', '3BHK', '4BHK', '5BHK'], p=[0.15, 0.35, 0.30, 0.15, 0.05])
    
    if category == '1BHK':
        size = int(np.random.uniform(500, 750))
        bedrooms = 1
        bathrooms = 1
        parking = np.random.choice([0, 1], p=[0.7, 0.3])
    elif category == '2BHK':
        size = int(np.random.uniform(800, 1100))
        bedrooms = 2
        bathrooms = np.random.choice([1, 2], p=[0.4, 0.6])
        parking = np.random.choice([0, 1], p=[0.4, 0.6])
    elif category == '3BHK':
        size = int(np.random.uniform(1200, 1600))
        bedrooms = 3
        bathrooms = np.random.choice([2, 3], p=[0.5, 0.5])
        parking = np.random.choice([0, 1], p=[0.1, 0.9])
    elif category == '4BHK':
        size = int(np.random.uniform(1800, 2400))
        bedrooms = 4
        bathrooms = np.random.choice([3, 4], p=[0.6, 0.4])
        parking = 1
    else: # 5BHK
        size = int(np.random.uniform(2500, 3500))
        bedrooms = 5
        bathrooms = np.random.choice([4, 5], p=[0.7, 0.3])
        parking = 1
        
    age = int(np.random.uniform(0, 25))
    
    # Calculate price using current market rates and other aspects
    base_rate = locality_rates[locality]
    base_price = (size * base_rate) / 100000.0  # Convert to Lakhs
    
    # Premium features
    bedroom_premium = (bedrooms - 1) * 3.0  # +3 Lakhs for each bedroom after the first
    bathroom_premium = (bathrooms - 1) * 1.5  # +1.5 Lakhs for each bathroom after the first
    parking_premium = parking * 3.0  # +3 Lakhs for parking space
    
    subtotal = base_price + bedroom_premium + bathroom_premium + parking_premium
    
    # Age depreciation (affects value at 1.2% per year, max 25% depreciation)
    age_multiplier = max(0.75, 1.0 - (0.012 * age))
    depreciated_price = subtotal * age_multiplier
    
    # Real-world market negotiation noise (+/- 5%)
    noise = np.random.uniform(0.95, 1.05)
    price_lakhs = depreciated_price * noise
    price_lakhs = round(price_lakhs, 2)
    
    return {
        'Size': size,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age': age,
        'Parking': parking,
        'Locality': locality,
        'Price (Lakhs)': price_lakhs
    }

# 1. Generate 150 properties
properties = [generate_random_property() for _ in range(150)]
df = pd.DataFrame(properties)

# Save to CSV
csv_path = "lko_data.csv"
df.to_csv(csv_path, index=False)
print(f"Dataset successfully created and saved to {csv_path} with {len(df)} rows.")

# 2. Data Preparation
# Convert locality using dummy encoding (one-hot encoding)
df_encoded = pd.get_dummies(df, columns=['Locality'], drop_first=True)

# Separate features (X) and target (Y)
X = df_encoded.drop(columns='Price (Lakhs)')
Y = df_encoded['Price (Lakhs)']

# Split train & test sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Model Training & Comparison
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42, n_estimators=100),
    'XGBoost': XGBRegressor(random_state=42, n_estimators=100, n_jobs=-1)
}

results = {}
best_model_name = None
best_r2 = -float('inf')
best_model = None

print("\n--- Model Evaluation Results ---")
print(f"{'Model Name':<20} | {'MAE (Lakhs)':<12} | {'R² Score':<10}")
print("-" * 50)

for name, model in models.items():
    model.fit(X_train_scaled, Y_train)
    y_pred = model.predict(X_test_scaled)
    
    mae = mean_absolute_value = mean_absolute_error(Y_test, y_pred)
    r2 = r2_score(Y_test, y_pred)
    
    results[name] = {'MAE': mae, 'R2': r2}
    print(f"{name:<20} | {mae:<12.4f} | {r2:<10.4f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_model = model

print("-" * 50)
print(f"Best Performing Model: {best_model_name} (R² Score: {best_r2:.4f})")

# 4. Save best model, scaler, and columns list
joblib.dump(best_model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'columns.pkl')

print("\nModel files saved:")
print("- model.pkl (Best model: {})".format(best_model_name))
print("- scaler.pkl")
print("- columns.pkl")
