# Car Price Prediction - Unegui.mn

A machine learning project to predict car prices from Unegui.mn listings using XGBoost.

## Project Overview

This project analyzes car listing data from Unegui.mn (Mongolia's largest online marketplace) and builds a regression model to predict car prices based on various features.

## Dataset

- **Source:** RawData.xlsx (scraped from Unegui.mn)
- **Original size:** 1,799 car listings
- **Final size:** 1,635 listings (after cleaning)

### Features (14 total)

| Feature | Type | Description |
|---------|------|-------------|
| engine_cc | Categorical | Engine size (e.g., 1.8 л, 2.5 л) |
| gearbox | Categorical | Transmission (Автомат, Механик) |
| steering | Categorical | Steering side (Зөв, Буруу) |
| type | Categorical | Car type (Суудлын тэрэг, Жийп) |
| color | Categorical | Exterior color |
| year | Numerical | Manufacturing year |
| import_year | Numerical | Year imported to Mongolia |
| fuel | Categorical | Fuel type (Бензин, Хайбрид, Дизель) |
| interior_color | Categorical | Interior color |
| leasing | Categorical | Leasing status |
| drive | Categorical | Drive type (FWD, AWD, RWD) |
| mileage | Numerical | Kilometers driven |
| condition | Categorical | Registration status |
| doors | Numerical | Number of doors |

### Target Variable
- **price:** Car price in MNT (Mongolian Tugrik)

## Project Steps

### Step 1: Data Loading
```python
import pandas as pd
df = pd.read_excel('RawData.xlsx')
```
- Load raw data from Excel file
- Drop unnecessary columns (url, id, date)

### Step 2: Data Cleaning
```python
df['mileage'] = df['mileage'].str.replace(' км', '').astype(float)
```
- Remove "км" suffix from mileage column
- Convert mileage to numeric type

### Step 3: Exploratory Data Analysis
- Visualize distributions of price and mileage
- Identify numerical vs categorical columns
- Create histograms and box plots

### Step 4: Outlier Detection & Removal
```python
# IQR Method
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
```
- Remove mileage outliers (> 500,000 km) - data entry errors
- Remove price outliers using IQR method
- Reduced dataset from 1,799 to 1,635 rows

### Step 5: Feature Engineering
```python
from sklearn.preprocessing import LabelEncoder

label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
```
- Encode categorical variables using LabelEncoder
- Store encoders for later use in prediction

### Step 6: Train-Test Split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
```
- Split data: 70% training, 30% testing
- Training set: 1,144 samples
- Test set: 491 samples

### Step 7: Model Training
```python
import xgboost as xgb

model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)
```
- Algorithm: XGBoost Regressor
- Hyperparameters: 100 trees, max depth 6, learning rate 0.1

### Step 8: Model Evaluation

| Metric | Value |
|--------|-------|
| R² Score | 0.8305 |
| RMSE | ~15,000,000 MNT |
| MAE | ~9,700,000 MNT |

- R² of 0.83 means the model explains 83% of price variance
- MAE used for price range calculation

### Step 9: Feature Importance

Top features affecting car price:
1. **year** (35%) - Most important
2. **engine_cc** (27%)
3. **drive** (10%)
4. **import_year** (7%)
5. **type** (6%)

### Step 10: Model Export
```python
import pickle

model_data = {
    'model': model,
    'label_encoders': label_encoders,
    'features': list(X.columns),
    'mae': mae,
    'r2': r2
}

with open('car_price_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)
```
- Save model and encoders to pickle file
- Used by Streamlit app for predictions

## Streamlit App

A web application for predicting car prices.

### Running the App
```bash
streamlit run streamlit_app.py
```

### Features
- Input car details through form
- Predict price with confidence range
- User-friendly interface

## File Structure

```
unegui car price prediction/
├── RawData.xlsx          # Raw data
├── app.ipynb             # Jupyter notebook (analysis & training)
├── car_price_model.pkl   # Trained model
├── streamlit_app.py      # Web application
└── README.md             # This file
```

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
xgboost
openpyxl
streamlit
```

## Usage

### Training the Model
1. Open `app.ipynb` in Jupyter/VS Code
2. Run all cells sequentially
3. Model saved to `car_price_model.pkl`

### Making Predictions
```python
import pickle

with open('car_price_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
# Use model.predict() with encoded features
```

## Results

The XGBoost model achieves:
- **83% accuracy** (R² Score)
- Predicts price within ~10M MNT margin
- Best predictors: year, engine size, drive type

## Future Improvements

- [ ] Add more data (more car listings)
- [ ] Try other algorithms (Random Forest, Neural Network)
- [ ] Feature engineering (car brand extraction)
- [ ] Cross-validation for better evaluation
- [ ] Hyperparameter tuning with GridSearch
