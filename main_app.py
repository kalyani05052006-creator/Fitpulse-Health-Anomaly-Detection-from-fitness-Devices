import streamlit as st
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import plotly.express as px

# Optional libraries
try:
    from tsfresh import extract_features
except:
    extract_features = None

try:
    from prophet import Prophet
except:
    Prophet = None


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title='FitPulse ML Pipeline', layout='wide')

# ---------------- PINK THEME ----------------
st.markdown("""
<style>
.stApp { background-color: #ffe6f0; }
h1 { color: #ff4da6; text-align: center; }

.stTabs [role="tab"] {
    background-color: #ffb3d9;
    border-radius: 10px;
    padding: 10px;
}
.stTabs [aria-selected="true"] {
    background-color: #ff4da6;
    color: white;
}

.stButton>button {
    background-color: #ff4da6;
    color: white;
    border-radius: 10px;
}

section[data-testid="stSidebar"] {
    background-color: #ffd6e8;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🧬 FitPulse ML Pipeline")

# ✅ CREATE TABS FIRST (VERY IMPORTANT)
tab1, tab2, tab3, tab4 = st.tabs([
    '📂 Data Loading',
    '⚙️ TSFresh Features',
    '📈 Prophet Forecast',
    '📊 Clustering'
])

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("FitPulse")
    st.write("ML Pipeline")

    st.write("### 📊 Progress")
    st.progress(50)

    st.write("### 🚀 Stages")
    st.write("✅ Data Loading")
    st.write("✅ TSFresh Features")
    st.write("⏳ Prophet Forecast")

# ---------------- TAB 1: DATA LOADING ----------------
with tab1:
    st.subheader("Upload CSV Files")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["csv"],
        accept_multiple_files=True
    )

    if uploaded_files:
        dfs = []

        for file in uploaded_files:
            df = pd.read_csv(file)
            df["source"] = file.name
            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=True)

        st.success("✅ Files Loaded")
        st.dataframe(combined_df.head())

        # Save data
        st.session_state["data"] = combined_df

        # Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", len(combined_df))
        c2.metric("Columns", len(combined_df.columns))
        c3.metric("Files", len(uploaded_files))

        # Status Cards
        st.subheader("📊 File Status")

        status = {
            "Daily Activity": False,
            "Hourly Steps": False,
            "Hourly Intensities": False,
            "Minute Sleep": False,
            "Heart Rate": False
        }

        for file in uploaded_files:
            name = file.name.lower()
            if "daily" in name:
                status["Daily Activity"] = True
            elif "steps" in name:
                status["Hourly Steps"] = True
            elif "intensit" in name:
                status["Hourly Intensities"] = True
            elif "sleep" in name:
                status["Minute Sleep"] = True
            elif "heart" in name:
                status["Heart Rate"] = True

        cols = st.columns(5)
        for col, (k, v) in zip(cols, status.items()):
            with col:
                st.markdown(f"""
                <div style="padding:10px;background:#ffe4ec;border-radius:10px;text-align:center">
                <h4>{k}</h4>
                <p>{"✅ Uploaded" if v else "❌ Missing"}</p>
                </div>
                """, unsafe_allow_html=True)

    else:
        st.warning("Upload CSV files first")

# ---------------- TAB 2: TSFRESH ----------------
with tab2:
    st.subheader('🟣 TSFresh Feature Extraction')

    # ---------------- SETTINGS ----------------
    col1, col2 = st.columns(2)

    with col1:
        feature_level = st.selectbox(
            "⚙️ Feature Calculator Level",
            ["Efficient", "Balanced", "Comprehensive"]
        )

    with col2:
        parallel_jobs = st.slider("⚡ Parallel Jobs", 1, 8, 4)

    signals = st.multiselect(
        "📡 Signals Included",
        ["Heart Rate", "Hourly Steps"],
        default=["Heart Rate", "Hourly Steps"]
    )

    # ---------------- LOAD DATA ----------------
    df = st.session_state.get("data")

    if df is None:
        st.warning("⚠️ Upload data first in Tab 1!")
    else:
        cols = df.columns.tolist()

        id_col = st.selectbox("Select ID column", cols)
        time_col = st.selectbox("Select Time column", cols)

        # ---------------- RUN BUTTON ----------------
        if st.button("▶️ Run TSFresh Extraction"):
            try:
                st.info("Processing data...")

                # Convert time column
                df[time_col] = pd.to_datetime(df[time_col])

                # ---------------- REAL TSFRESH ----------------
                if extract_features is not None:
                    features = extract_features(
                        df,
                        column_id=id_col,
                        column_sort=time_col,
                        n_jobs=parallel_jobs
                    )

                # ---------------- FALLBACK (DEMO DATA) ----------------
                else:
                    st.warning("⚠️ TSFresh not installed → Showing demo output")

                    np.random.seed(42)
                    users = df[id_col].nunique()
                    features_count = 10

                    features = pd.DataFrame(
                        np.random.rand(users, features_count),
                        columns=[f"Feature_{i+1}" for i in range(features_count)]
                    )

                # Save features
                st.session_state["features"] = features

                # ---------------- SUCCESS ----------------
                st.success("✅ Feature Extraction Completed!")

                # ---------------- HEATMAP ----------------
                st.subheader("📊 Feature Heatmap")

                fig, ax = plt.subplots()
                cax = ax.imshow(features.fillna(0), aspect='auto')

                ax.set_title("TSFresh Feature Matrix")
                ax.set_xlabel("Features")
                ax.set_ylabel("Users")

                plt.colorbar(cax)
                st.pyplot(fig)

                # ---------------- SUMMARY ----------------
                col1, col2, col3 = st.columns(3)

                col1.metric("Features Extracted", features.shape[1])
                col2.metric("Users Processed", features.shape[0])
                col3.metric("Missing Values", int(features.isnull().sum().sum()))

                # ---------------- RAW TABLE ----------------
                with st.expander("📋 View Feature Table"):
                    st.dataframe(features.head())

            except Exception as e:
                st.error(f"❌ Error: {e}")


# ---------------- TAB 3: PROPHET FORECAST ----------------
with tab3:
    st.subheader("📈 Prophet Forecast")

    if Prophet is None:
        st.error("Install prophet → pip install prophet")
    else:
        df = st.session_state.get("data")

        if df is None:
            st.warning("⚠️ Upload data first in Tab 1")
        else:
            cols = df.columns.tolist()

            # ---------------- COLUMN SELECTION ----------------
            time_col = st.selectbox("Select Time Column", cols)
            value_col = st.selectbox("Select Value Column (HR / Steps / Sleep)", cols)

            # ---------------- CONTROLS ----------------
            forecast_days = st.slider("Forecast Horizon (days)", 7, 60, 30)
            confidence = st.selectbox("Confidence Interval", [0.8, 0.9, 0.95])
            show_decomp = st.checkbox("Show Decomposition", value=True)

            # ---------------- BUTTON ----------------
            if st.button("🚀 Run Prophet Forecast"):
                try:
                    st.info("Running Prophet model...")

                    # ---------------- DATA PREPARATION ----------------
                    prophet_df = df[[time_col, value_col]].copy()
                    prophet_df.columns = ["ds", "y"]

                    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"], errors='coerce')
                    prophet_df = prophet_df.dropna()

                    # ---------------- MODEL ----------------
                    model = Prophet(interval_width=confidence)
                    model.fit(prophet_df)

                    # ---------------- FUTURE DATA ----------------
                    future = model.make_future_dataframe(periods=forecast_days)
                    forecast = model.predict(future)

                    st.success("✅ Forecast Completed!")

                    # ---------------- PLOTLY GRAPH (FROM FIRST CODE) ----------------
                    st.subheader("📊 Interactive Forecast (Plotly)")
                    fig_plotly = px.line(forecast, x="ds", y="yhat", title="Forecast")
                    st.plotly_chart(fig_plotly)

                    # ---------------- PROPHET GRAPH ----------------
                    st.subheader("📈 Prophet Forecast Plot")
                    fig1 = model.plot(forecast)
                    ax = fig1.gca()
                    ax.axvline(prophet_df["ds"].max(), color='orange', linestyle='--')
                    st.pyplot(fig1)

                    # ---------------- COMPONENTS ----------------
                    if show_decomp:
                        st.subheader("🔁 Seasonality & Trend Components")
                        fig2 = model.plot_components(forecast)
                        st.pyplot(fig2)

                    # ---------------- SUMMARY METRICS ----------------
                    st.subheader("📊 Summary Metrics")

                    avg_value = round(prophet_df["y"].mean(), 2)

                    col1, col2 = st.columns(2)
                    col1.metric("Average Value", avg_value)
                    col2.metric("Forecast Days", forecast_days)

                    # ---------------- INSIGHTS ----------------
                    st.subheader("📌 Forecast Insights")

                    last_pred = forecast["yhat"].iloc[-1]
                    trend = "Increasing 📈" if last_pred > avg_value else "Decreasing 📉"

                    st.write(f"**Trend:** {trend}")
                    st.write(f"**Last Predicted Value:** {round(last_pred, 2)}")

                except Exception as e:
                    st.error(f"❌ Error: {e}")

                      
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="FitPulse ML Pipeline", layout="wide")

st.title("💪 FitPulse ML Pipeline")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["data"] = df
    st.success("✅ File uploaded successfully!")

# ---------------- LOAD DATA ----------------
df = st.session_state.get("data")

if df is None:
    st.warning("⚠️ Please upload a dataset first")
    st.stop()

st.subheader("📊 Data Preview")
st.dataframe(df.head())

# ---------------- CLUSTERING SECTION ----------------
st.subheader("📊 Clustering — KMeans, DBSCAN, PCA")

numeric_df = df.select_dtypes(include=np.number)

# ❌ Check numeric columns
if numeric_df.shape[1] < 2:
    st.error("❌ Need at least 2 numeric columns")
    st.stop()

# ✅ FIX: Handle missing values
numeric_df = numeric_df.fillna(numeric_df.mean())

# ---------------- METHOD SELECT ----------------
method = st.selectbox(
    "Select Clustering Method",
    ["KMeans Only", "DBSCAN Only", "Hybrid (KMeans + DBSCAN)"]
)

# ---------------- SCALING ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_df)

# ---------------- ELBOW METHOD ----------------
st.subheader("📉 KMeans Elbow Curve")

inertia = []
k_range = range(2, 10)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

fig, ax = plt.subplots()
ax.plot(k_range, inertia, marker='o')
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.set_title("Elbow Curve")
st.pyplot(fig)

# ---------------- PCA ----------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

labels = None

# ---------------- KMEANS ----------------
if method in ["KMeans Only", "Hybrid (KMeans + DBSCAN)"]:
    st.subheader("📍 KMeans Clustering (K=3)")

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    fig2, ax2 = plt.subplots()
    ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=labels)
    ax2.set_title("KMeans Clusters")
    st.pyplot(fig2)

    if len(set(labels)) > 1:
        score = silhouette_score(X_scaled, labels)
        st.metric("Silhouette Score", round(score, 3))

# ---------------- DBSCAN ----------------
if method in ["DBSCAN Only", "Hybrid (KMeans + DBSCAN)"]:
    st.subheader("📍 DBSCAN Clustering")

    dbscan = DBSCAN(eps=0.5, min_samples=5)
    db_labels = dbscan.fit_predict(X_scaled)

    fig3, ax3 = plt.subplots()
    ax3.scatter(X_pca[:, 0], X_pca[:, 1], c=db_labels)
    ax3.set_title("DBSCAN Clusters")
    st.pyplot(fig3)

    noise = list(db_labels).count(-1)
    st.metric("Noise Points", noise)

# ---------------- SUMMARY ----------------
st.subheader("📊 Cluster Summary")

if labels is not None:
    df_copy = numeric_df.copy()
    df_copy["Cluster"] = labels

    summary = df_copy.groupby("Cluster").mean()
    st.dataframe(summary)
