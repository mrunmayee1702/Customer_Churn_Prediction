import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Dataset",
    layout="wide"
)

df = pd.read_csv(
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

st.title("Telco Customer Churn Dataset")

st.write(
    f"Rows: {df.shape[0]} | Columns: {df.shape[1]}"
)

st.dataframe(df)