import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")


# ---------- Load saved models (cached so they load only once) ----------
@st.cache_resource
def load_models():
    scaler = joblib.load("models/rfm_scaler.pkl")
    kmeans = joblib.load("models/kmeans_model.pkl")
    labels = joblib.load("models/cluster_labels.pkl")
    recommendations = joblib.load("models/product_recommendations.pkl")
    return scaler, kmeans, labels, recommendations


scaler, kmeans, cluster_labels, recommendations = load_models()
product_list = sorted(recommendations.keys())

SEGMENT_INFO = {
    "High-Value": ("🏆", "Recent, frequent, big spender — reward with VIP offers and loyalty perks."),
    "Regular": ("🔁", "Steady purchaser, not premium — upsell and loyalty programs."),
    "Occasional": ("🛍️", "Buys rarely with low spend — encourage repeat purchases."),
    "At-Risk": ("⚠️", "Hasn't purchased in a long time — target with win-back campaigns."),
}

# ---------- Sidebar navigation ----------
st.sidebar.title("🛒 Shopper Spectrum")
page = st.sidebar.radio("Navigation", ["Home", "Clustering", "Recommendation"])

# ---------- Home ----------
if page == "Home":
    st.title("🛒 Shopper Spectrum")
    st.subheader("Customer Segmentation and Product Recommendations in E-Commerce")
    st.write(
        "This app uses transaction data from an online retailer to:\n"
        "- **Segment customers** with RFM analysis (Recency, Frequency, Monetary) and KMeans clustering\n"
        "- **Recommend similar products** with item-based collaborative filtering (cosine similarity)"
    )
    st.info("Use the sidebar to open the **Clustering** or **Recommendation** module.")

# ---------- Customer Segmentation ----------
elif page == "Clustering":
    st.title("Customer Segmentation")

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=3, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=1000.0, step=50.0)

    if st.button("Predict Cluster"):
        x = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        x_scaled = scaler.transform(np.log1p(x))
        segment = cluster_labels[kmeans.predict(x_scaled)[0]]
        icon, advice = SEGMENT_INFO[segment]
        st.success(f"{icon} This customer belongs to: **{segment}**")
        st.write(advice)

# ---------- Product Recommendation ----------
elif page == "Recommendation":
    st.title("Product Recommender")

    query = st.text_input("Enter Product Name", placeholder="e.g. GREEN VINTAGE SPOT BEAKER")
    query_clean = query.strip().upper()

    # Exact match, otherwise let the user pick from partial matches
    selected = None
    if query_clean:
        if query_clean in recommendations:
            selected = query_clean
        else:
            matches = [p for p in product_list if query_clean in p]
            if matches:
                selected = st.selectbox(f"{len(matches)} matching product(s) — choose one:", matches)
            else:
                st.warning("No product found with that name. Try another word.")

    if st.button("Get Recommendations"):
        if selected is None:
            st.error("Please enter a valid product name first.")
        else:
            st.write(f"Products similar to **{selected}**:")
            for i, (product, score) in enumerate(recommendations[selected].items(), start=1):
                with st.container(border=True):
                    st.markdown(f"**{i}. {product}**")
                    st.caption(f"Similarity score: {score:.3f}")