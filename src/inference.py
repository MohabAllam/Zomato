import pandas as pd
import joblib

# Load inputs
inputs = joblib.load('metadata/inputs.pkl')

# Load Model
model = joblib.load('models/LGBM.pkl')

def make_prediction(values):

    'Takes Input values from user through Streamlit Ui and return prediction'

    # Create predicted row
    predicted_row = pd.DataFrame(data= [values], columns= inputs)
    # Make Prediction
    result = model.predict(predicted_row)[0]

    return result