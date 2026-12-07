
import streamlit as st

st.set_page_config(
    page_title="AI Machine Learning Studio",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Machine Learning Studio")
st.caption(
    "Platform eksperimen Machine Learning dengan MongoDB dan Groq AI"
)

# Menu navigasi
menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "Dashboard",
        "Regression",
        "Classification",
        "Clustering",
        "MongoDB Database",
        "Riwayat Eksperimen",
        "AI Assistant"
    ]
)

if menu == "Dashboard":
    st.header("Dashboard")
    st.write("Selamat datang di AI Machine Learning Studio.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "3")
    col2.metric("Database", "MongoDB")
    col3.metric("AI Assistant", "Groq")

    st.info(
        "Pilih menu di sebelah kiri untuk mulai menggunakan aplikasi."
    )

elif menu == "Regression":
    from pages.regression import *

elif menu == "Classification":
    from pages.classification import *

elif menu == "Clustering":
    from pages.clustering import *

elif menu == "MongoDB Database":
    from pages.mongodb_database import show_page
    show_page()

elif menu == "Riwayat Eksperimen":
    from pages.experiment_history import show_page
    show_page()

elif menu == "AI Assistant":
    from pages.ai_assistant import show_page
    show_page()
