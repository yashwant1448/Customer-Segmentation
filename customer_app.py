import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Page Configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# Title
st.title("🛍️ Customer Segmentation using K-Means")
st.write("Upload the Mall_Customers.csv dataset to analyze customer segments.")

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload Mall_Customers.csv",
    type=["csv"]
)

# Stop if no file uploaded
if uploaded_file is None:
    st.info("Please upload Mall_Customers.csv")
    st.stop()

# Read CSV
try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Error reading file: {e}")
    st.stop()

# Preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

# Validate columns
required_columns = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

for col in required_columns:
    if col not in df.columns:
        st.error(f"Required column '{col}' not found.")
        st.stop()

# Features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Elbow Method
st.subheader("📈 Elbow Method")

wcss = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(X)
    wcss.append(model.inertia_)

fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.plot(range(1, 11), wcss, marker="o")

ax1.set_title("Elbow Method")
ax1.set_xlabel("Number of Clusters")
ax1.set_ylabel("WCSS")

st.pyplot(fig1)

# Cluster Selection
st.subheader("⚙️ Configure Clusters")

n_clusters = st.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

# Train Model
kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X)

# Visualization
st.subheader("🎯 Customer Segments")

fig2, ax2 = plt.subplots(figsize=(10, 7))

scatter = ax2.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=100,
    edgecolors="black"
)

centers = kmeans.cluster_centers_

ax2.scatter(
    centers[:, 0],
    centers[:, 1],
    c="red",
    s=400,
    marker="X",
    label="Centroids"
)

for i, center in enumerate(centers):
    ax2.annotate(
        f"C{i}",
        (center[0], center[1]),
        fontsize=11,
        fontweight="bold"
    )

ax2.set_title("Customer Segmentation")
ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
ax2.legend()

plt.colorbar(scatter, ax=ax2)

st.pyplot(fig2)

# Summary
st.subheader("📋 Cluster Summary")

summary = (
    df.groupby("Cluster")
    .agg({
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean"
    })
    .round(2)
)

st.dataframe(summary)

# Download
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Segmented Data",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)