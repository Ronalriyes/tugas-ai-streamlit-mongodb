
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from modules.database import save_experiment

st.title("🎯 Classification")
st.write("Eksperimen Logistic Regression dan Decision Tree")

uploaded_file = st.file_uploader(
    "Upload dataset CSV",
    type=["csv"],
    key="classification_upload"
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["classification_data"] = df
    st.success("Dataset berhasil dimuat!")

elif "classification_data" in st.session_state:
    df = st.session_state["classification_data"]

else:
    st.info("Upload dataset CSV untuk memulai.")
    st.stop()

st.subheader("1. Preview Dataset")
st.dataframe(df.head())

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_columns) < 2:
    st.error("Dataset harus memiliki minimal dua kolom numerik.")
    st.stop()

target_options = [
    col for col in numeric_columns
    if df[col].nunique() <= 10
]

if not target_options:
    st.error(
        "Tidak ditemukan kolom target klasifikasi "
        "dengan jumlah kelas yang sesuai."
    )
    st.stop()

target = st.selectbox(
    "Pilih kolom target (Y)",
    target_options,
    index=(
        target_options.index("lulus")
        if "lulus" in target_options else 0
    ),
    key="classification_target"
)

features = st.multiselect(
    "Pilih fitur (X)",
    [col for col in numeric_columns if col != target],
    default=[col for col in numeric_columns if col != target],
    key="classification_features"
)

test_size = st.slider(
    "Persentase data testing",
    10, 40, 20,
    key="classification_test_size"
)

if st.button("🚀 Training Classification"):
    if not features:
        st.error("Pilih minimal satu fitur.")
        st.stop()

    data = df[features + [target]].dropna()
    X = data[features]
    y = data[target]

    if y.nunique() < 2:
        st.error("Target harus memiliki minimal dua kelas.")
        st.stop()

    if y.value_counts().min() < 2:
        st.error(
            "Setiap kelas harus memiliki minimal dua data "
            "untuk stratified split."
        )
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size / 100,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision": float(precision_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )),
            "Recall": float(recall_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )),
            "F1-score": float(f1_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            ))
        }

        predictions[name] = y_pred

    st.session_state["classification_results"] = results
    st.session_state["classification_predictions"] = predictions
    st.session_state["classification_y_test"] = y_test
    st.session_state["classification_models"] = models
    st.session_state["classification_features_used"] = features

    # Simpan riwayat eksperimen ke MongoDB
    for name, metrics in results.items():
        try:
            save_experiment(
                model_name=name,
                parameters={
                    "features": features,
                    "target": target,
                    "test_size": test_size,
                    "random_state": 42,
                    "max_iter": 1000 if name == "Logistic Regression" else None
                },
                metrics=metrics
            )
        except Exception as e:
            st.warning(
                f"Gagal menyimpan riwayat {name}: {e}"
            )
        else:
            st.success(
                f"Riwayat {name} berhasil disimpan ke MongoDB!"
            )

if "classification_results" in st.session_state:
    st.subheader("2. Hasil Evaluasi")

    result_df = pd.DataFrame(
        st.session_state["classification_results"]
    ).T

    st.dataframe(result_df)

    st.subheader("3. Confusion Matrix")

    model_choice = st.selectbox(
        "Pilih model",
        list(st.session_state["classification_predictions"].keys()),
        key="classification_model_choice"
    )

    y_test = st.session_state["classification_y_test"]
    y_pred = st.session_state["classification_predictions"][model_choice]

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 4))
    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_choice}")

    st.pyplot(fig)

    st.subheader("4. Prediksi Data Baru")

    input_values = {}

    for feature in st.session_state["classification_features_used"]:
        input_values[feature] = st.number_input(
            f"Masukkan {feature}",
            value=0.0,
            key=f"class_input_{feature}"
        )

    if st.button("Prediksi Kelas"):
        new_data = pd.DataFrame([input_values])
        model = st.session_state["classification_models"][model_choice]
        prediction = model.predict(new_data)[0]

        st.success(f"Hasil prediksi kelas: {prediction}")
