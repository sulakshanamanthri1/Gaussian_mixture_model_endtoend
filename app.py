import streamlit as st

from src.clustering_utils import (
    load_data,
    preprocess_data,
    load_model,
    plot_clusters
)

st.set_page_config(
    page_title="Gaussian Mixture Model",
    layout="wide"
)

st.title("🎯 Gaussian Mixture Model (GMM) Clustering")

st.markdown(
    """
    This application performs clustering using
    Gaussian Mixture Models on the Penguins dataset.
    """
)

# Load Dataset
df = load_data()

st.subheader("Dataset Preview")

st.dataframe(df.head())

# Preprocessing
X_scaled, df_clean = preprocess_data(df)

# Load Model
model = load_model()

# Predict Clusters
clusters = model.predict(X_scaled)

df_clean["Cluster"] = clusters

# Cluster Visualization
st.subheader("Cluster Visualization")

fig = plot_clusters(df_clean)

st.pyplot(fig)

# Clustered Dataset
st.subheader("Clustered Dataset")

st.dataframe(df_clean.head())

# Cluster Summary
st.subheader("Cluster Summary")

summary = df_clean.groupby(
    "Cluster"
).mean(
    numeric_only=True
)

st.dataframe(summary)

# Cluster Distribution
st.subheader("Cluster Distribution")

st.bar_chart(
    df_clean["Cluster"].value_counts()
)

# Cluster Probabilities
st.subheader("Cluster Membership Probabilities")

probabilities = model.predict_proba(X_scaled)

st.dataframe(
    probabilities[:10]
)