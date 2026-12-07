
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from modules.database import save_experiment

st.title("📈 Regression")
st.write("Eksperimen Linear Regression dan Random Forest Regression")

st.subheader("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload file CSV",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["regression_data"] = df
    st.success("Dataset berhasil dimuat!")

elif "regression_data" in st.session_state:
    df = st.session_state["regression_data"]

else:
    st.info("Upload dataset CSV untuk memulai.")
    st.stop()

st.subheader("2. Preview Dataset")
st.dataframe(df.head())

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_columns) < 2:
    st.error("Dataset harus memiliki minimal dua kolom numerik.")
    st.stop()

target = st.selectbox(
    "Pilih kolom target (Y)",
    numeric_columns
)

features = st.multiselect(
    "Pilih kolom fitur (X)",
    [col for col in numeric_columns if col != target],
    default=[col for col in numeric_columns if col != target]
)

test_size = st.slider(
    "Persentase data testing",
    min_value=10,
    max_value=40,
    value=20
)

if st.button("🚀 Training Model"):
    if not features:
        st.error("Pilih minimal satu fitur.")
        st.stop()

    data = df[features + [target]].dropna()

    if len(data) < 5:
        st.error("Dataset terlalu sedikit untuk training.")
        st.stop()

    X = data[features]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size / 100,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    results = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": float(r2_score(y_test, y_pred))
        }

        predictions[name] = y_pred

    st.session_state["regression_results"] = results
    st.session_state["regression_predictions"] = predictions
    st.session_state["regression_y_test"] = y_test
    st.session_state["regression_features"] = features
    st.session_state["regression_models"] = models

    # Simpan riwayat eksperimen ke MongoDB
    for name, metrics in results.items():
        try:
            save_experiment(
                model_name=name,
                parameters={
                    "features": features,
                    "target": target,
                    "test_size": test_size,
                    "n_estimators": 100 if name == "Random Forest" else None
                },
                metrics=metrics
            )
        except Exception as e:
            st.warning(f"Gagal menyimpan riwayat {name}: {e}")
        else:
            st.success(f"Riwayat {name} berhasil disimpan ke MongoDB!")

if "regression_results" in st.session_state:
    st.subheader("3. Hasil Evaluasi")

    result_df = pd.DataFrame(
        st.session_state["regression_results"]
    ).T

    st.dataframe(result_df)

    st.subheader("4. Grafik Prediksi vs Aktual")

    model_choice = st.selectbox(
        "Pilih model untuk grafik",
        list(st.session_state["regression_predictions"].keys())
    )

    y_test = st.session_state["regression_y_test"]
    y_pred = st.session_state["regression_predictions"][model_choice]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, y_pred, alpha=0.7)

    min_value = min(y_test.min(), y_pred.min())
    max_value = max(y_test.max(), y_pred.max())

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        "r--"
    )

    ax.set_xlabel("Nilai Aktual")
    ax.set_ylabel("Nilai Prediksi")
    ax.set_title(f"Actual vs Predicted - {model_choice}")

    st.pyplot(fig)

    st.subheader("5. Prediksi Data Baru")

    input_values = {}

    for feature in st.session_state["regression_features"]:
        input_values[feature] = st.number_input(
            f"Masukkan nilai {feature}",
            value=0.0,
            key=f"input_{feature}"
        )

    if st.button("Prediksi Data Baru"):
        new_data = pd.DataFrame([input_values])

        model = st.session_state["regression_models"][model_choice]
        prediction = model.predict(new_data)[0]

        st.success(f"Hasil prediksi: {prediction:.4f}")
