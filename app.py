import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# =========================================================
# Load Model and Artifacts
# =========================================================
@st.cache_resource
def load_artifacts():
    model = load_model("genus_cnn_2bit.h5")
    le = joblib.load("label_encoder.pkl")
    return model, le

model, le = load_artifacts()
SEQ_LEN = 300

# =========================================================
# Helper Functions
# =========================================================
def clean_sequence(seq):
    seq = str(seq).upper()
    return re.sub(r'[^ATCG]', '', seq)

def two_bit_encode(seq, seq_len=SEQ_LEN):
    mapping = {"A":0, "T":1, "C":2, "G":3}
    encoded = [mapping.get(base, 0) for base in seq[:seq_len]]
    while len(encoded) < seq_len:
        encoded.append(0)
    return np.array(encoded)

def shannon_index(series):
    counts = series.value_counts()
    proportions = counts / counts.sum()
    H = -np.sum(proportions * np.log(proportions))
    S = len(counts)
    return H / np.log(S) if S > 1 else 0

def simpson_index(series):
    counts = series.value_counts()
    proportions = counts / counts.sum()
    D = np.sum(proportions ** 2)
    return 1 - D

# =========================================================
# Endangered Species Data
# =========================================================
ENDANGERED_SPECIES = {
    "Cyprinodon macularius", "Dionda diaboli", "Gila nigrescens",
    "Ictalurus pricei", "Poecilia velifera", "Tiaroga cobitis",
    "Gila robusta", "Gila ditaenia", "Gila purpurea",
    "Etheostoma grahami", "Cyprinodon eremus", "Notropis simus",
    "Lucania interioris", "Prietella phreatophila"
}
ENDANGERED_GENERA = {sp.split()[0] for sp in ENDANGERED_SPECIES}

# =========================================================
# Streamlit Layout
# =========================================================
st.set_page_config(page_title="Genus & Endangered Species Analyzer", page_icon="🧬", layout="wide")
st.title("🧬 Genus Prediction and Biodiversity Analysis System")

tabs = st.tabs([
    "🔹 Single Sequence Prediction",
    "🔹 Batch Sequence Prediction",
    "🚨 Endangered Species Finder",
    "📊 Shannon Index",
    "📊 Simpson Index"
])

# =========================================================
# 1️⃣ Single Sequence Prediction
# =========================================================
with tabs[0]:
    st.header("🔹 Single Sequence Genus Prediction")
    st.markdown("Enter a single DNA sequence to predict its **genus** using the trained CNN model.")

    seq_input = st.text_area("Paste DNA Sequence (A, T, C, G only):", height=150)
    if st.button("🔍 Predict Genus", key="single_predict"):
        seq_clean = clean_sequence(seq_input)
        if len(seq_clean) == 0:
            st.error("❌ Invalid sequence. Must contain only A, T, C, or G.")
        else:
            X = np.array([two_bit_encode(seq_clean)])
            y_pred_probs = model.predict(X)
            y_pred_idx = np.argmax(y_pred_probs, axis=1)
            genus = le.inverse_transform(y_pred_idx)[0]
            prob = y_pred_probs[0][y_pred_idx[0]]

            st.success(f"✅ **Predicted Genus:** {genus} (Confidence: {prob:.4f})")

            if genus in ENDANGERED_GENERA:
                st.error(f"🚨 ALERT: The genus **{genus}** contains endangered species!")

# =========================================================
# 2️⃣ Batch Sequence Prediction
# =========================================================
with tabs[1]:
    st.header("🔹 Batch Sequence Genus Prediction")
    st.info("Upload a CSV file with a column named `sequence` to predict the genus for each sequence.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"], key="batch")
    if uploaded:
        df = pd.read_csv(uploaded)
        if "sequence" not in df.columns:
            st.error("❌ CSV must contain a 'sequence' column.")
        else:
            df["sequence"] = df["sequence"].apply(clean_sequence)
            X = np.array([two_bit_encode(seq) for seq in df["sequence"]])
            y_pred_probs = model.predict(X)
            y_pred_idx = np.argmax(y_pred_probs, axis=1)
            df["predicted_genus"] = le.inverse_transform(y_pred_idx)
            df["confidence"] = [probs[idx] for probs, idx in zip(y_pred_probs, y_pred_idx)]

            if "sequence_id" in df.columns:
                df = df.drop(columns=["sequence_id"])

            st.dataframe(df.head(10))
            st.success("✅ Predictions generated successfully!")

            st.download_button("📥 Download Predictions CSV", data=df.to_csv(index=False).encode("utf-8"),
                               file_name="batch_predictions.csv", mime="text/csv")

# =========================================================
# 3️⃣ Endangered Species Finder
# =========================================================
with tabs[2]:
    st.header("🚨 Endangered Species Detection")
    st.markdown("Check whether your input sequences belong to **endangered genera**.")
    mode = st.radio("Select Input Type", ["Single Sequence", "Upload CSV"], key="danger_mode")

    if mode == "Single Sequence":
        seq_input = st.text_area("Enter DNA sequence:", height=150, key="danger_seq")
        if st.button("Check for Endangered", key="danger_btn"):
            seq_clean = clean_sequence(seq_input)
            X = np.array([two_bit_encode(seq_clean)])
            y_pred_probs = model.predict(X)
            y_pred_idx = np.argmax(y_pred_probs, axis=1)
            genus = le.inverse_transform(y_pred_idx)[0]
            is_endangered = "Yes" if genus in ENDANGERED_GENERA else "No"

            st.info(f"**Predicted Genus:** {genus}")
            st.write(f"**Is Endangered?** {is_endangered}")

            if is_endangered == "Yes":
                st.error(f"🚨 ALERT: The genus **{genus}** contains endangered species!")
            else:
                st.success(f"✅ The predicted genus **{genus}** has no known endangered species.")

    elif mode == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="danger_csv")
        if uploaded:
            df = pd.read_csv(uploaded)
            if "sequence" not in df.columns:
                st.error("❌ CSV must contain a 'sequence' column.")
            else:
                df["sequence"] = df["sequence"].apply(clean_sequence)
                X = np.array([two_bit_encode(seq) for seq in df["sequence"]])
                y_pred_probs = model.predict(X)
                y_pred_idx = np.argmax(y_pred_probs, axis=1)
                df["predicted_genus"] = le.inverse_transform(y_pred_idx)
                df["is_endangered"] = df["predicted_genus"].apply(lambda g: "Yes" if g in ENDANGERED_GENERA else "No")

                if "sequence_id" in df.columns:
                    df = df.drop(columns=["sequence_id"])

                endangered_count = (df["is_endangered"] == "Yes").sum()
                total_count = len(df)

                st.subheader("📊 Endangered Species Summary")
                st.write(f"**Total Sequences:** {total_count}")
                st.write(f"**Endangered Predicted:** {endangered_count}")

                # ✅ Pie Chart Visualization
                st.subheader("🧬 Endangered vs Non-Endangered Distribution")
                fig, ax = plt.subplots(figsize=(5, 5))
                df["is_endangered"].value_counts().plot(
                    kind="pie", autopct="%1.1f%%", colors=["#FF9999", "#99FF99"],
                    startangle=90, ax=ax, legend=True, labels=["Endangered", "Not Endangered"]
                )
                ax.set_ylabel("")
                ax.set_title("Proportion of Endangered Predictions")
                st.pyplot(fig)

                if endangered_count > 0:
                    st.error(f"🚨 ALERT: {endangered_count} endangered sequences detected!")
                    st.dataframe(df[df["is_endangered"] == "Yes"])
                else:
                    st.success("✅ No endangered genera detected.")

                st.download_button("📥 Download Endangered Analysis CSV",
                                   df.to_csv(index=False).encode("utf-8"),
                                   file_name="endangered_analysis.csv", mime="text/csv")

# =========================================================
# 4️⃣ Shannon Index
# =========================================================
with tabs[3]:
    st.header("📊 Shannon Diversity Index (H')")
    st.markdown("""
    The **Shannon Index (H')** measures how evenly genera are distributed.  
    - **High (≥ 0.6):** Even, diverse genera distribution  
    - **Medium (0.3–0.6):** Some dominance  
    - **Low (< 0.3):** One or few genera dominate  
    """)

    uploaded = st.file_uploader("Upload CSV for Shannon Index", type=["csv"], key="shannon")
    if uploaded:
        df = pd.read_csv(uploaded)
        if "predicted_genus" not in df.columns:
            st.error("❌ CSV must contain a 'predicted_genus' column.")
        else:
            H = shannon_index(df["predicted_genus"])
            interp = ("🔴 Low diversity: dominated by one genus."
                      if H < 0.3 else "🟡 Moderate diversity: uneven genus presence."
                      if H < 0.6 else "🟢 High diversity: genera evenly distributed.")
            st.metric("Shannon Index (H')", f"{H:.4f}")
            st.write(interp)

            st.subheader("🧬 Genus Distribution")
            fig, ax = plt.subplots(figsize=(10, 4))
            df["predicted_genus"].value_counts().plot(kind="bar", ax=ax, color="lightblue", edgecolor="black")
            ax.set_xlabel("Genus")
            ax.set_ylabel("Count")
            ax.set_title("Predicted Genus Distribution")
            st.pyplot(fig)

# =========================================================
# 5️⃣ Simpson Index
# =========================================================
with tabs[4]:
    st.header("📊 Simpson Diversity Index (1 - D)")
    st.markdown("""
    The **Simpson Index (1 − D)** measures the chance that two random sequences  
    belong to **different genera**.  
    - **High (≥ 0.85):** Very diverse, balanced  
    - **Medium (0.6–0.85):** Some unevenness  
    - **Low (< 0.6):** Dominated by few genera  
    """)

    uploaded = st.file_uploader("Upload CSV for Simpson Index", type=["csv"], key="simpson")
    if uploaded:
        df = pd.read_csv(uploaded)
        if "predicted_genus" not in df.columns:
            st.error("❌ CSV must contain a 'predicted_genus' column.")
        else:
            D = simpson_index(df["predicted_genus"])
            interp = ("🔴 Low diversity: dominated by few genera."
                      if D < 0.6 else "🟡 Moderate diversity: some imbalance."
                      if D < 0.85 else "🟢 High diversity: evenly distributed genera.")
            st.metric("Simpson Index (1-D)", f"{D:.4f}")
            st.write(interp)

            st.subheader("🧬 Genus Distribution")
            fig, ax = plt.subplots(figsize=(10, 4))
            df["predicted_genus"].value_counts().plot(kind="bar", ax=ax, color="lightgreen", edgecolor="black")
            ax.set_xlabel("Genus")
            ax.set_ylabel("Count")
            ax.set_title("Predicted Genus Distribution")
            st.pyplot(fig)
