import streamlit as st
import pandas as pd
import numpy as np
import pickle as pk

# ------------------ PAGE CONFIG ------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# ------------------ CUSTOM CSS ------------------

st.markdown("""
<style>

.stApp{
    background-color:#f4f6f9;
}

.main .block-container{
    max-width:1000px;
    padding-top:2rem;
}

.title{
    font-size:42px;
    font-weight:bold;
    text-align:center;
    color:#0F172A;
}

.subtitle{
    text-align:center;
    color:#555;
    font-size:18px;
    margin-bottom:30px;
}

.card{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 3px 15px rgba(0,0,0,0.15);
}

.stButton>button{
    width:100%;
    height:55px;
    background:#2563EB;
    color:white;
    border:none;
    border-radius:10px;
    font-size:20px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1E40AF;
}

.result{
    background:#10B981;
    color:white;
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:28px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------

model = pk.load(open("model.pkl","rb"))

# ------------------ LOAD DATA ------------------

cars_data = pd.read_csv("Cardetails.xls")

def get_brand_name(car_name):
    return car_name.split(" ")[0]

cars_data["name"] = cars_data["name"].apply(get_brand_name)

# ------------------ TITLE ------------------

st.markdown("""
<h1 style="
text-align:center;
font-size:65px;
font-weight:900;
color:#0F172A;
letter-spacing:1px;">
🚗 Car Price Prediction
</h1>

<h4 style="
text-align:center;
color:#64748B;
font-weight:500;">
Predict Used Car Price using Machine Learning
</h4>
""", unsafe_allow_html=True)

st.markdown("---")

# ------------------ SIDEBAR ------------------

with st.sidebar:
    st.title("🚗 Car Price Predictor")

    st.markdown("---")

    st.info("""
### About

Predict the resale value of your used car using a Machine Learning model.

### Features

✅ Fast Prediction

✅ Multiple Car Brands

✅ Clean Interface

✅ Machine Learning
""")

    st.markdown("---")
    st.success("Developed using ❤️ Python & Streamlit")

# ------------------ INPUT SECTION ------------------

st.markdown("## 🚘 Enter Car Details")

left, right = st.columns(2)

# LEFT COLUMN
with left:

    name = st.selectbox(
        "🚘 Car Brand",
        sorted(cars_data["name"].unique())
    )

    year = st.slider(
        "📅 Manufacturing Year",
        1994,
        2024,
        2018
    )

    km_driven = st.slider(
        "🛣️ Kilometers Driven",
        0,
        300000,
        50000
    )

    fuel = st.selectbox(
        "⛽ Fuel Type",
        cars_data["fuel"].unique()
    )

    seller_type = st.selectbox(
        "👤 Seller Type",
        cars_data["seller_type"].unique()
    )

# RIGHT COLUMN
with right:

    transmission = st.selectbox(
        "⚙️ Transmission",
        cars_data["transmission"].unique()
    )

    owner = st.selectbox(
        "👥 Owner",
        cars_data["owner"].unique()
    )

    mileage = st.slider(
        "🚗 Mileage (km/l)",
        10,
        40,
        18
    )

    engine = st.slider(
        "🔧 Engine (CC)",
        700,
        5000,
        1200
    )

    max_power = st.slider(
        "💪 Max Power (BHP)",
        0,
        200,
        80
    )

    seats = st.slider(
        "💺 Number of Seats",
        2,
        10,
        5
    )

st.markdown("<br>", unsafe_allow_html=True)

# ------------------ PREDICT BUTTON ------------------

if st.button("🚗 Predict Price"):

    input_data_model = pd.DataFrame(
        [[
            name,
            year,
            km_driven,
            fuel,
            seller_type,
            transmission,
            owner,
            mileage,
            engine,
            max_power,
            seats
        ]],
        columns=[
            'name',
            'year',
            'km_driven',
            'fuel',
            'seller_type',
            'transmission',
            'owner',
            'mileage',
            'engine',
            'max_power',
            'seats'
        ]
    )

    # ------------------ Encoding ------------------

    input_data_model['owner'] = input_data_model['owner'].replace(
        ['First Owner','Second Owner','Third Owner',
         'Fourth & Above Owner','Test Drive Car'],
        [1,2,3,4,5]
    )

    input_data_model['fuel'] = input_data_model['fuel'].replace(
        ['Diesel','Petrol','LPG','CNG'],
        [1,2,3,4]
    )

    input_data_model['seller_type'] = input_data_model['seller_type'].replace(
        ['Individual','Dealer','Trustmark Dealer'],
        [1,2,3]
    )

    input_data_model['transmission'] = input_data_model['transmission'].replace(
        ['Manual','Automatic'],
        [1,2]
    )

    input_data_model['name'] = input_data_model['name'].replace(
        ['Maruti','Skoda','Honda','Hyundai','Toyota','Ford',
         'Renault','Mahindra','Tata','Chevrolet','Datsun',
         'Jeep','Mercedes-Benz','Mitsubishi','Audi',
         'Volkswagen','BMW','Nissan','Lexus','Jaguar',
         'Land','MG','Volvo','Daewoo','Kia','Fiat',
         'Force','Ambassador','Ashok','Isuzu','Opel'],
        list(range(1,32))
    )

    # ------------------ Prediction ------------------

    car_price = model.predict(input_data_model)

    st.markdown("<br>", unsafe_allow_html=True)

    st.success("Prediction Completed Successfully ✅")

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(135deg,#2563eb,#1d4ed8);
            padding:30px;
            border-radius:20px;
            text-align:center;
            color:white;
            margin-top:20px;
            box-shadow:0px 5px 15px rgba(0,0,0,0.25);
        ">

        <h2>💰 Estimated Car Price</h2>

        <h1 style="font-size:45px;">
        ₹ {car_price[0]:,.0f}
        </h1>

        <p>This is the predicted resale price based on your inputs.</p>

        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("---")

st.caption("© 2026 Car Price Prediction | Built with ❤️ using Streamlit & Machine Learning")