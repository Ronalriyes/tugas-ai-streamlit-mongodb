
import streamlit as st
import pandas as pd
import json
import os

from modules.database import get_collection


def show_page():
    st.title("📚 Riwayat Eksperimen")
    st.write(
        "Daftar eksperimen Machine Learning yang tersimpan "
        "di MongoDB atau penyimpanan lokal."
    )

    if st.button("🔄 Refresh Riwayat"):
        st.rerun()

    records = []

    # Coba membaca riwayat dari MongoDB
    try:
        collection = get_collection("experiment_history")
        records = list(
            collection.find().sort("created_at", -1)
        )
        st.success("Riwayat berhasil dibaca dari MongoDB.")

    except Exception:
        # Jika MongoDB gagal, baca file JSON lokal
        file_path = os.path.join(
            "data", "experiment_history.json"
        )

        if os.path.exists(file_path):
            try:
                with open(
                    file_path, "r", encoding="utf-8"
                ) as file:
                    records = json.load(file)

                records.reverse()
                st.warning(
                    "MongoDB tidak dapat diakses. "
                    "Menampilkan riwayat dari penyimpanan lokal."
                )

            except Exception as e:
                st.error(f"Gagal membaca riwayat lokal: {e}")
                return
        else:
            st.warning(
                "MongoDB tidak dapat diakses dan "
                "file riwayat lokal belum tersedia."
            )
            return

    if not records:
        st.info("Belum ada riwayat eksperimen.")
        return

    tampil = []

    for record in records:
        tampil.append({
            "ID": str(record.get("_id", "Lokal")),
            "Model": record.get("model_name", ""),
            "Parameter": json.dumps(
                record.get("parameters", {}),
                ensure_ascii=False,
                default=str
            ),
            "Metrik": json.dumps(
                record.get("metrics", {}),
                ensure_ascii=False,
                default=str
            ),
            "Waktu": record.get("created_at", "")
        })

    df = pd.DataFrame(tampil)

    st.subheader("Ringkasan Eksperimen")

    col1, col2 = st.columns(2)

    col1.metric("Total Eksperimen", len(records))
    col2.metric("Jenis Model", df["Model"].nunique())

    st.subheader("Tabel Riwayat Eksperimen")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Detail Eksperimen")

    pilihan = st.selectbox(
        "Pilih model untuk melihat detail",
        range(len(records)),
        format_func=lambda i: (
            f"{records[i].get('model_name', 'Model')} "
            f"- {records[i].get('created_at', '')}"
        )
    )

    selected = records[pilihan]

    st.write("**Nama Model:**", selected.get("model_name"))

    st.write("**Parameter:**")
    st.json(selected.get("parameters", {}))

    st.write("**Metrik Evaluasi:**")
    st.json(selected.get("metrics", {}))

    st.write("**Waktu Eksperimen:**")
    st.write(str(selected.get("created_at", "")))
