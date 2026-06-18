import streamlit as st
import pandas as pd
import altair as alt
import joblib
import numpy as np



# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction System",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Title
st.markdown(
    """
    <h1 style='text-align: center; color: #1E88E5;'>
        Customer Churn Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)


# EDA SECTION


st.header("EDA Analysis")

# Graph 1
st.subheader("Contract Type vs Churn")

contract_df = pd.crosstab(
    df["Contract"],
    df["Churn"]
).reset_index()

chart1 = alt.Chart(contract_df).transform_fold(
    ["No", "Yes"],
    as_=["Churn", "Count"]
).mark_bar().encode(
    x=alt.X("Contract:N", title="Contract Type"),
    y=alt.Y("Count:Q", title="Customers"),
    color=alt.Color(
        "Churn:N",
        scale=alt.Scale(
            domain=["No", "Yes"],
            range=["#4CAF50", "#F44336"]
        )
    )
).properties(
    height=400
)

st.altair_chart(
    chart1,
    use_container_width=True
)

st.markdown("---")

# Graph 2
st.subheader("Internet Service vs Churn")

internet_df = pd.crosstab(
    df["InternetService"],
    df["Churn"]
).reset_index()

chart2 = alt.Chart(internet_df).transform_fold(
    ["No", "Yes"],
    as_=["Churn", "Count"]
).mark_bar().encode(
    x=alt.X("InternetService:N", title="Internet Service"),
    y=alt.Y("Count:Q", title="Customers"),
    color=alt.Color(
        "Churn:N",
        scale=alt.Scale(
            domain=["No", "Yes"],
            range=["#2196F3", "#FF9800"]
        )
    )
).properties(
    height=400
)

st.altair_chart(
    chart2,
    use_container_width=True
)



# Customer Details SECTION



st.markdown("---")

st.markdown(
    """
    <h2 style='text-align: center;'>
        Customer Details
    </h2>
    """,
    unsafe_allow_html=True
)


# ROW 1


col1, col2, col3, col4 = st.columns(4)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

with col2:
    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

with col3:
    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

with col4:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )


# ROW 2

col1, col2, col3, col4 = st.columns(4)

with col1:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        value=12
    )

with col2:
    phone_service = st.selectbox(
        "Phone Service",
        ["No", "Yes"]
    )

with col3:
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

with col4:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

# ROW 3

col1, col2, col3, col4 = st.columns(4)

with col1:
    online_security = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )

with col2:
    online_backup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

with col3:
    device_protection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

with col4:
    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )

# ROW 4

col1, col2, col3, col4 = st.columns(4)

with col1:
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

with col2:
    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

with col3:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with col4:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["No", "Yes"]
    )

# ROW 5

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# ROW 6

col1, col2 = st.columns(2)

with col1:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0
    )

with col2:
    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0
    )






st.markdown("---")

# MODEL SELECTION


st.markdown(
    """
    <h2 style='text-align: center;'>
        Select Machine Learning Model
    </h2>
    """,
    unsafe_allow_html=True
)

selected_model = st.selectbox(
    "Choose Model",
    [
        "Random Forest",
        "Decision Tree",
        "SVM",
        "XGBoost"
    ]
)

st.write("")

# PREDICT BUTTON

left, center, right = st.columns([2, 1, 2])

with center:
    predict = st.button(
        "Predict",
        use_container_width=True
    )






# PREDICTION

if predict:

    # Load encoders and scaler
    encoders = joblib.load("encoders.pkl")
    scaler = joblib.load("scaler.pkl")

    # Load selected model
    if selected_model == "Random Forest":
        model = joblib.load("random_forest_model.pkl")

    elif selected_model == "Decision Tree":
        model = joblib.load("decision_tree_model.pkl")

    elif selected_model == "SVM":
        model = joblib.load("svm_model.pkl")

    elif selected_model == "XGBoost":
        model = joblib.load("xgboost_model.pkl")

    # Encode categorical inputs

    gender = encoders["gender"].transform([gender])[0]

    partner = encoders["Partner"].transform(
        [partner]
    )[0]

    dependents = encoders["Dependents"].transform(
        [dependents]
    )[0]

    phone_service = encoders["PhoneService"].transform(
        [phone_service]
    )[0]

    multiple_lines = encoders["MultipleLines"].transform(
        [multiple_lines]
    )[0]

    internet_service = encoders["InternetService"].transform(
        [internet_service]
    )[0]

    online_security = encoders["OnlineSecurity"].transform(
        [online_security]
    )[0]

    online_backup = encoders["OnlineBackup"].transform(
        [online_backup]
    )[0]

    device_protection = encoders["DeviceProtection"].transform(
        [device_protection]
    )[0]

    tech_support = encoders["TechSupport"].transform(
        [tech_support]
    )[0]

    streaming_tv = encoders["StreamingTV"].transform(
        [streaming_tv]
    )[0]

    streaming_movies = encoders["StreamingMovies"].transform(
        [streaming_movies]
    )[0]

    contract = encoders["Contract"].transform(
        [contract]
    )[0]

    paperless_billing = encoders["PaperlessBilling"].transform(
        [paperless_billing]
    )[0]

    payment_method = encoders["PaymentMethod"].transform(
        [payment_method]
    )[0]

    # Create input array

    input_data = np.array([[
        gender,
        senior_citizen,
        partner,
        dependents,
        tenure,
        phone_service,
        multiple_lines,
        internet_service,
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies,
        contract,
        paperless_billing,
        payment_method,
        monthly_charges,
        total_charges
    ]])

    # Apply scaling
    input_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data)

    st.markdown("---")

    st.subheader("Prediction Result")

    st.write(
        f"Selected Model: {selected_model}"
    )

    if prediction[0] == 1:
        st.error("Customer Will Churn")

    else:
        st.success("Customer Will Not Churn")







## side bar

with st.sidebar:

    st.title("Project Information")

    st.write("Dataset")
    st.info("Telco Customer Churn Dataset")

    st.write("Models Used")
    st.success("Random Forest")
    st.success("Decision Tree")
    st.success("SVM")
    st.success("XGBoost")

    st.write("Total Features")
    st.info("19")

    st.write("Target Variable")
    st.info("Churn")