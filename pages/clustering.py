
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from modules.database import save_experiment

st.title("🔍 Clustering")
st.write("Eksperimen KMeans dan DBSCAN")

uploaded_file = st.file_uploader(
    "Upload dataset CSV",
    type=["csv"],
    key="clustering_upload"
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["clustering_data"] = df
elif "clustering_data" in st.session_state:
    df = st.session_state["clustering_data"]
else:
    st.info("Upload dataset CSV untuk memulai.")
    st.stop()

st.subheader("1. Preview Dataset")
st.dataframe(df.head())

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_columns) < 2:
    st.error("Dataset membutuhkan minimal dua kolom numerik.")
    st.stop()

features = st.multiselect(
    "Pilih fitur untuk clustering",
    numeric_columns,
    default=numeric_columns,
    key="clustering_features"
)

if len(features) < 2:
    st.warning("Pilih minimal dua fitur.")
    st.stop()

data = df[features].replace(
    [np.inf, -np.inf], np.nan
).dropna()

if len(data) < 5:
    st.error("Data valid terlalu sedikit. Minimal 5 baris.")
    st.stop()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

st.subheader("2. Elbow Method")

max_k = min(8, len(data) - 1)
k_values = list(range(2, max_k + 1))
inertias = []

for k_value in range(1, max_k + 1):
    model = KMeans(
        n_clusters=k_value,
        random_state=42,
        n_init=10
    )
    model.fit(X_scaled)
    inertias.append(model.inertia_)

fig, ax = plt.subplots()
ax.plot(
    range(1, max_k + 1),
    inertias,
    marker="o"
)
ax.set_xlabel("Jumlah Cluster (K)")
ax.set_ylabel("Inertia")
ax.set_title("Elbow Method")
st.pyplot(fig)

st.subheader("3. KMeans Clustering")

k = st.slider(
    "Pilih jumlah cluster KMeans",
    min_value=2,
    max_value=max_k,
    value=min(3, max_k)
)

if st.button("Jalankan KMeans"):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    result = data.copy()
    result["Cluster"] = labels

    score = silhouette_score(X_scaled, labels)

    st.session_state["kmeans_result"] = result
    st.session_state["kmeans_score"] = score
    st.session_state["kmeans_labels"] = labels

    # Simpan riwayat KMeans ke MongoDB
    try:
        save_experiment(
            model_name="KMeans",
            parameters={
                "features": features,
                "n_clusters": k,
                "random_state": 42,
                "n_init": 10
            },
            metrics={
                "Silhouette Score": float(score),
                "Jumlah Cluster": int(k),
                "Jumlah Data": int(len(data))
            }
        )
        st.success(
            "Riwayat KMeans berhasil disimpan ke MongoDB!"
        )
    except Exception as e:
        st.warning(f"Gagal menyimpan riwayat KMeans: {e}")

if "kmeans_result" in st.session_state:
    st.metric(
        "KMeans Silhouette Score",
        f"{st.session_state['kmeans_score']:.4f}"
    )

    st.write("Hasil pengelompokan:")
    st.dataframe(st.session_state["kmeans_result"])

    st.subheader("4. PCA 2D Scatter Plot")

    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)

    plot_data = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "Cluster": st.session_state[
            "kmeans_labels"
        ].astype(str)
    })

    fig, ax = plt.subplots()

    for cluster in sorted(plot_data["Cluster"].unique()):
        subset = plot_data[
            plot_data["Cluster"] == cluster
        ]

        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"Cluster {cluster}",
            alpha=0.7
        )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Visualisasi Cluster dengan PCA")
    ax.legend()

    st.pyplot(fig)

    st.subheader("5. Profil Rata-rata Cluster")

    profile = st.session_state[
        "kmeans_result"
    ].groupby("Cluster")[features].mean()

    st.dataframe(profile)

st.divider()
st.subheader("6. DBSCAN Clustering")

eps = st.slider(
    "Nilai eps",
    min_value=0.1,
    max_value=3.0,
    value=0.8,
    step=0.1
)

min_samples = st.slider(
    "Minimum samples",
    min_value=2,
    max_value=10,
    value=3
)

if st.button("Jalankan DBSCAN"):
    dbscan = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = dbscan.fit_predict(X_scaled)

    result_dbscan = data.copy()
    result_dbscan["Cluster"] = labels

    unique_clusters = set(labels)
    valid_clusters = unique_clusters - {-1}

    st.session_state["dbscan_result"] = result_dbscan
    st.session_state["dbscan_labels"] = labels

    if len(valid_clusters) >= 2:
        mask = labels != -1

        score = silhouette_score(
            X_scaled[mask],
            labels[mask]
        )

        st.session_state["dbscan_score"] = score
    else:
        st.session_state["dbscan_score"] = None
        score = None

    # Simpan riwayat DBSCAN ke MongoDB
    metrics_dbscan = {
        "Jumlah Cluster": int(len(valid_clusters)),
        "Jumlah Noise": int(np.sum(labels == -1)),
        "Jumlah Data": int(len(data))
    }

    if score is not None:
        metrics_dbscan["Silhouette Score"] = float(score)

    try:
        save_experiment(
            model_name="DBSCAN",
            parameters={
                "features": features,
                "eps": float(eps),
                "min_samples": int(min_samples)
            },
            metrics=metrics_dbscan
        )
        st.success(
            "Riwayat DBSCAN berhasil disimpan ke MongoDB!"
        )
    except Exception as e:
        st.warning(f"Gagal menyimpan riwayat DBSCAN: {e}")

if "dbscan_result" in st.session_state:
    st.write("Hasil DBSCAN:")
    st.dataframe(st.session_state["dbscan_result"])

    score = st.session_state["dbscan_score"]

    if score is not None:
        st.metric(
            "DBSCAN Silhouette Score",
            f"{score:.4f}"
        )
    else:
        st.warning(
            "Silhouette Score tidak dapat dihitung: "
            "DBSCAN belum menghasilkan minimal dua "
            "cluster non-noise."
        )

    labels = st.session_state["dbscan_labels"]

    st.write(
        f"Jumlah cluster (tanpa noise): "
        f"{len(set(labels) - {-1})}"
    )

    st.write(
        f"Jumlah data noise: {int(np.sum(labels == -1))}"
    )
