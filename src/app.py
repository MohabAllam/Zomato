import streamlit as st
import joblib
from inference import make_prediction

st.title('Zomato India Restaurants Success Prediction')

# Load Unqiue Values Dict
unique_values_dict = joblib.load('metadata/unique_values_dict.pkl')

# Create Input Widgets
online_order = st.selectbox('online_order', unique_values_dict['online_order'])
book_table = st.selectbox('book_table', unique_values_dict['book_table'])
location = st.selectbox('location', unique_values_dict['location'])
rest_type = st.multiselect('rest_type', unique_values_dict['rest_type'])
cuisines = st.multiselect('cuisines', unique_values_dict['cuisines'])
approx_cost_for_two = st.number_input('approx_cost(for two people)',
                                      min_value= unique_values_dict['approx_cost(for two people)'].min(),
                                      max_value= unique_values_dict['approx_cost(for two people)'].max(),
                                      step= 1.0)

# Predict Success
if st.button('Predict'):

    result = make_prediction(values= [online_order, book_table, location, rest_type, cuisines, approx_cost_for_two])

    if result == 1:
        st.success('Restaurant would Success')

    else:
        st.error('Restaurant Would Fail')