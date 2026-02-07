import streamlit as st
import pickle
import numpy as np

# Load the model
@st.cache_resource
def load_model():
    with open('car_price_model.pkl', 'rb') as f:
        return pickle.load(f)

model_data = load_model()
model = model_data['model']
label_encoders = model_data['label_encoders']
features = model_data['features']
mae = model_data['mae']

# Page config
st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")

st.title("🚗 Car Price Prediction")
st.markdown("Enter car details to predict the price range")

# Create two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Car Specifications")
    
    engine_cc = st.selectbox("Engine Size", 
        options=['1.5 л', '1.8 л', '2.0 л', '2.4 л', '2.5 л', '2.7 л', '3.0 л', '3.3 л', '3.5 л', '4.0 л'],
        index=1)
    
    gearbox = st.selectbox("Gearbox", 
        options=['Автомат', 'Механик'],
        index=0)
    
    steering = st.selectbox("Steering", 
        options=['Зөв', 'Буруу'],
        index=0)
    
    car_type = st.selectbox("Car Type", 
        options=['Суудлын тэрэг', 'Жийп', 'Гэр бүлийн'],
        index=0)
    
    fuel = st.selectbox("Fuel Type", 
        options=['Бензин', 'Хайбрид', 'Дизель', 'Цахилгаан', 'Газ'],
        index=0)
    
    drive = st.selectbox("Drive Type", 
        options=['Урдаа FWD', 'Бүх дугуй 4WD', 'Хойноо RWD'],
        index=0)
    
    doors = st.selectbox("Doors", options=[2, 4, 5], index=1)

with col2:
    st.subheader("Car Details")
    
    year = st.slider("Manufacturing Year", min_value=2000, max_value=2025, value=2018)
    
    import_year = st.slider("Import Year", min_value=2000, max_value=2026, value=2020)
    
    mileage = st.number_input("Mileage (km)", min_value=0, max_value=500000, value=50000, step=1000)
    
    color = st.selectbox("Color", 
        options=['Цагаан', 'Хар', 'Саарал', 'Сувдан цагаан', 'Хар саарал', 'Улаан', 'Хөх', 'Цэнхэр', 'Цайвар цэнхэр', 'Бусад'],
        index=0)
    
    interior_color = st.selectbox("Interior Color", 
        options=['Хар', 'Саарал', 'Шаргал', 'Бусад', 'Цагаан шар', 'Бор'],
        index=0)
    
    leasing = st.selectbox("Leasing", 
        options=['Лизинггүй', 'ББСБ лизингтэй', 'Банкны лизингтэй', 'Хувь лизингтэй'],
        index=0)
    
    condition = st.selectbox("Condition", 
        options=['Дугаар авсан', 'Дугаартай нь зарна', 'Дугаар аваагүй', '00 гүйлттэй'],
        index=0)

# Predict button
st.markdown("---")
if st.button("🔮 Predict Price", type="primary", use_container_width=True):
    # Create sample dictionary
    sample = {
        'engine_cc': engine_cc,
        'gearbox': gearbox,
        'steering': steering,
        'type': car_type,
        'color': color,
        'year': year,
        'import_year': import_year,
        'fuel': fuel,
        'interior_color': interior_color,
        'leasing': leasing,
        'drive': drive,
        'mileage': mileage,
        'condition': condition,
        'doors': doors
    }
    
    # Encode features
    encoded = []
    for col in features:
        if col in label_encoders:
            try:
                val = label_encoders[col].transform([str(sample[col])])[0]
            except ValueError:
                val = 0
        else:
            val = sample[col]
        encoded.append(val)
    
    # Predict
    prediction = model.predict(np.array([encoded]).astype(np.float32))[0]
    price_min = max(0, prediction - mae)
    price_max = prediction + mae
    
    # Display results
    st.markdown("---")
    st.subheader("💰 Predicted Price")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Minimum", f"₮{price_min:,.0f}")
    with col2:
        st.metric("Predicted", f"₮{prediction:,.0f}")
    with col3:
        st.metric("Maximum", f"₮{price_max:,.0f}")
    
    st.success(f"**Price Range: ₮{price_min:,.0f} - ₮{price_max:,.0f} MNT**")
