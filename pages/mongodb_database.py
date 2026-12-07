
import streamlit as st
import pandas as pd
from datetime import datetime
from modules.database import get_collection


def show_page():
    st.title("🗄️ MongoDB Database")
    st.caption("Kelola data menggunakan MongoDB Atlas")

    # Periksa koneksi MongoDB
    try:
        collection = get_collection("data_ai")
        records = list(collection.find())

    except Exception as e:
        st.error(
            "Tidak dapat terhubung ke MongoDB Atlas. "
            "Fitur CRUD sementara tidak tersedia."
        )
        st.warning(
            "Data MongoDB tidak diubah. "
            "Silakan coba kembali ketika koneksi pulih."
        )
        with st.expander("Detail kesalahan"):
            st.code(str(e))
        return

    # CREATE
    st.subheader("➕ Tambah Data")

    with st.form("form_tambah_data"):
        nama = st.text_input("Nama data")
        kategori = st.selectbox(
            "Kategori",
            ["Regresi", "Klasifikasi", "Klasterisasi"]
        )
        nilai = st.number_input("Nilai", min_value=0.0)
        tambah = st.form_submit_button("Simpan Data")

        if tambah:
            if nama.strip():
                try:
                    collection.insert_one({
                        "nama": nama,
                        "kategori": kategori,
                        "nilai": nilai,
                        "waktu": datetime.now()
                    })
                    st.success("Data berhasil disimpan ke MongoDB!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Gagal menyimpan data: {e}")
            else:
                st.warning("Nama data harus diisi.")

    st.divider()

    # READ
    st.subheader("📋 Daftar Data")

    if records:
        tampil = []

        for record in records:
            tampil.append({
                "ID": str(record["_id"]),
                "Nama": record.get("nama", ""),
                "Kategori": record.get("kategori", ""),
                "Nilai": record.get("nilai", 0)
            })

        st.dataframe(
            pd.DataFrame(tampil),
            use_container_width=True
        )
    else:
        st.info("Belum ada data di database.")

    st.divider()

    # UPDATE AND DELETE
    st.subheader("✏️ Ubah atau Hapus Data")

    if records:
        pilihan = {
            f'{r.get("nama", "Tanpa nama")} - {str(r["_id"])[-6:]}': r
            for r in records
        }

        selected_label = st.selectbox(
            "Pilih data",
            list(pilihan.keys())
        )

        selected = pilihan[selected_label]

        with st.form("form_update_data"):
            nama_baru = st.text_input(
                "Nama baru",
                value=selected.get("nama", "")
            )

            kategori_list = [
                "Regresi", "Klasifikasi", "Klasterisasi"
            ]

            kategori_baru = st.selectbox(
                "Kategori baru",
                kategori_list,
                index=(
                    kategori_list.index(selected.get("kategori"))
                    if selected.get("kategori") in kategori_list
                    else 0
                )
            )

            nilai_baru = st.number_input(
                "Nilai baru",
                value=float(selected.get("nilai", 0))
            )

            update = st.form_submit_button("Update Data")

            if update:
                try:
                    collection.update_one(
                        {"_id": selected["_id"]},
                        {"$set": {
                            "nama": nama_baru,
                            "kategori": kategori_baru,
                            "nilai": nilai_baru
                        }}
                    )
                    st.success("Data berhasil diperbarui!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Gagal memperbarui data: {e}")

        if st.button("🗑️ Hapus Data Terpilih"):
            try:
                collection.delete_one(
                    {"_id": selected["_id"]}
                )
                st.success("Data berhasil dihapus!")
                st.rerun()
            except Exception as e:
                st.error(f"Gagal menghapus data: {e}")
