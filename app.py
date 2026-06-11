import streamlit as st
import joblib
import pandas as pd
model =joblib.load("final_model.pkl")
st.title("House Price Prediction")
OverallQual = st.number_input("Overall Quality", min_value=1,
    max_value=10,
    value=5)
GrLivArea = st.number_input("Living Area",min_value=1800,
    max_value=2030,
    value=2000)
GarageCars = st.number_input("Garage Cars", min_value=0,
    max_value=10,
    value=2)
GarageArea = st.number_input("Garage Area")
TotalBsmtSF = st.number_input("Total Basement Area")
FirstFlrSF = st.number_input("1st Floor Area")
FullBath = st.number_input("Full Bathrooms")
TotRmsAbvGrd = st.number_input("Total Rooms")
YearBuilt = st.number_input("Year Built")
YearRemodAdd = st.number_input("Year Remodeled")
MasVnrArea = st.number_input("Masonry Veneer Area")
Fireplaces = st.number_input("Fireplaces")
if st.button("Predict Price"):
          data = pd.DataFrame([[
                  OverallQual, GrLivArea, GarageCars, GarageArea, TotalBsmtSF, FirstFlrSF, FullBath,
                    TotRmsAbvGrd, YearBuilt, YearRemodAdd, MasVnrArea, Fireplaces
]], columns=[
    "OverallQual", "GrLivArea", "GarageCars", "GarageArea", "TotalBsmtSF", "1stFlrSF", "FullBath",
    "TotRmsAbvGrd", "YearBuilt", "YearRemodAdd", "MasVnrArea", "Fireplaces"
])
          prediction = model.predict(data)
          st.success(f"Predicted Price: ${prediction[0]:,.2f}")