import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="✈️",
    layout="centered"
)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("✈️ Customer Churn Prediction")
st.markdown("### Travel Industry · Random Forest Classifier")
st.markdown("---")
st.markdown("""
Predict whether a customer is likely to **churn** (stop using the service)  
based on their profile and travel behavior.  
**Model Accuracy: 86.91% | AUC: 0.9559**
""")

# ── Sidebar Input ─────────────────────────────────────────────────────────────
st.sidebar.header("🧾 Customer Details")

age = st.sidebar.slider("Age", min_value=18, max_value=70, value=30)

frequent_flyer = st.sidebar.selectbox(
    "Frequent Flyer?",
    options=["No", "Yes"]
)

annual_income = st.sidebar.selectbox(
    "Annual Income Class",
    options=["Low Income", "Middle Income", "High Income"]
)

services_opted = st.sidebar.slider(
    "Number of Services Opted",
    min_value=1, max_value=6, value=3
)

account_synced = st.sidebar.selectbox(
    "Account Synced to Social Media?",
    options=["No", "Yes"]
)

booked_hotel = st.sidebar.selectbox(
    "Booked Hotel or Not?",
    options=["No", "Yes"]
)

# ── Encoding (must match LabelEncoder from training) ─────────────────────────
# FrequentFlyer        : No=0, Yes=1
# AnnualIncomeClass    : High Income=0, Low Income=1, Middle Income=2
# AccountSyncedToSocialMedia : No=0, Yes=1
# BookedHotelOrNot     : No=0, Yes=1

def encode_inputs():
    return pd.DataFrame([{
        "Age": age,
        "FrequentFlyer": 0 if frequent_flyer == "No" else 1,
        "AnnualIncomeClass": {"High Income": 0, "Low Income": 1, "Middle Income": 2}[annual_income],
        "ServicesOpted": services_opted,
        "AccountSyncedToSocialMedia": 0 if account_synced == "No" else 1,
        "BookedHotelOrNot": 0 if booked_hotel == "No" else 1
    }])

# ── Customer Profile Table ────────────────────────────────────────────────────
st.subheader("📋 Customer Profile")
profile_df = pd.DataFrame({
    "Feature": ["Age", "Frequent Flyer", "Annual Income Class",
                "Services Opted", "Account Synced to Social Media",
                "Booked Hotel"],
    "Value": [age, frequent_flyer, annual_income,
              services_opted, account_synced, booked_hotel]
})
st.table(profile_df)

st.markdown("---")

# ── Predict Button ────────────────────────────────────────────────────────────
if st.button("🔍 Predict Churn", use_container_width=True):
    input_df = encode_inputs()
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    churn_prob = probability[1] * 100
    no_churn_prob = probability[0] * 100

    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️  This customer is likely to **CHURN**")
    else:
        st.success(f"✅  This customer is **NOT** likely to churn")

    col1, col2 = st.columns(2)
    col1.metric("Churn Probability", f"{churn_prob:.1f}%")
    col2.metric("Retention Probability", f"{no_churn_prob:.1f}%")

    # Probability bar chart
    st.subheader("📊 Prediction Confidence")
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(
        ["Not Churned", "Churned"],
        [no_churn_prob, churn_prob],
        color=["#2ecc71", "#e74c3c"],
        edgecolor="black", height=0.4
    )
    for bar, val in zip(bars, [no_churn_prob, churn_prob]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va='center', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 120)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Churn vs Retention Probability", fontsize=12, fontweight='bold')
    sns.despine()
    st.pyplot(fig)

    # Feature importance
    st.subheader("📌 Feature Importance")
    feature_names = ["Age", "FrequentFlyer", "AnnualIncomeClass",
                     "ServicesOpted", "AccountSyncedToSocialMedia", "BookedHotelOrNot"]
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    colors = sns.color_palette("viridis", len(feature_names))
    ax2.bar(range(len(feature_names)), importances[indices],
            color=colors, edgecolor='black')
    ax2.set_xticks(range(len(feature_names)))
    ax2.set_xticklabels([feature_names[i] for i in indices],
                        rotation=30, ha='right', fontsize=9)
    ax2.set_ylabel("Importance Score")
    ax2.set_title("Random Forest – Feature Importance", fontsize=12, fontweight='bold')
    sns.despine()
    st.pyplot(fig2)

    # Recommendation
    st.subheader("💡 Business Recommendation")
    if prediction == 1:
        st.warning("""
        **Retention Actions Suggested:**
        - Offer a personalized discount or loyalty reward
        - Assign a dedicated customer success agent
        - Send re-engagement email with exclusive travel deals
        - Invite to loyalty program if not enrolled
        """)
    else:
        st.info("""
        **Customer Retention Status: Stable**
        - Continue regular engagement through newsletters
        - Upsell additional services based on travel history
        - Monitor for any change in booking behavior
        """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center>Built with Streamlit · Random Forest · scikit-learn · Accuracy: 86.91%</center>",
    unsafe_allow_html=True
)
