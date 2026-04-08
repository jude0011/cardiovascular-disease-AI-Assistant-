import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo
import shap
import matplotlib.pyplot as plt

# 1. Setup the Page
st.set_page_config(page_title="Cardiac AI Assistant", layout="wide")
st.title("🩺 Medical AI: Heart Disease Assistant")
st.write("This assistant uses the official UCI Cleveland Dataset and SHAP Explainable AI to predict and explain cardiac risk.")

# 2. Load the Data & Train Model
@st.cache_resource # We use cache_resource for the model to keep it in memory
def load_and_prep_model():
    # Fetch from UCI
    heart_disease = fetch_ucirepo(id=45) 
    X = heart_disease.data.features
    y = heart_disease.data.targets
    
    # Simple cleaning: fill any missing values with the average (common in UCI data)
    X = X.fillna(X.mean())
    
    # Train the "Brain"
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y.values.ravel())
    return model, X

model, X_train = load_and_prep_model()

# 3. Create Sidebar Inputs
st.sidebar.header("Patient Clinical Vitals")
def user_input_features():
    age = st.sidebar.slider("Age", 1, 100, 50)
    sex = st.sidebar.selectbox("Sex (1=Male, 0=Female)", (1, 0))
    cp = st.sidebar.slider("Chest Pain Type (0-3)", 0, 3, 1)
    trestbps = st.sidebar.slider("Resting Blood Pressure", 80, 200, 120)
    chol = st.sidebar.slider("Cholesterol", 100, 600, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", (0, 1))
    restecg = st.sidebar.slider("Resting ECG Results", 0, 2, 0)
    thalach = st.sidebar.slider("Max Heart Rate", 60, 220, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina (1=Yes, 0=No)", (0, 1))
    oldpeak = st.sidebar.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0)
    slope = st.sidebar.slider("ST Slope", 0, 2, 1)
    ca = st.sidebar.slider("Major Vessels (0-3)", 0, 3, 0)
    thal = st.sidebar.slider("Thalassemia (1=Normal, 2=Fixed, 3=Reversible)", 1, 3, 2)
    
    data = {'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
            'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
            'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal}
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# 4. Display Prediction Results
st.subheader("Analysis Result")
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

col1, col2 = st.columns(2)
with col1:
    if prediction[0] == 1:
        st.error("### Result: HIGH RISK DETECTED")
    else:
        st.success("### Result: LOW RISK DETECTED")

with col2:
    confidence = prediction_proba[0][int(prediction[0])] * 100
    st.metric("Model Confidence", f"{confidence:.2f}%")

st.divider()

# 5. Explainable AI (SHAP)
st.subheader("🔍 AI Reasoning: Why this result?")
st.write("The chart below explains which symptoms most influenced the AI's decision for **this specific patient**.")

# SHAP logic
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(input_df)

# Plotting
fig, ax = plt.subplots(figsize=(10, 4))
# We use the index [1] for the positive class (Heart Disease)
shap.plots.bar(shap.Explanation(values=shap_values[0][:,1], 
                                base_values=explainer.expected_value[1], 
                                data=input_df.iloc[0], 
                                feature_names=X_train.columns), show=False)
st.pyplot(plt.gcf())

st.info("**Interpretation:** Features in **Red** increased the risk score, while features in **Blue** decreased it.")