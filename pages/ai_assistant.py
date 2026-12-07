
import streamlit as st
from groq import Groq


def show_page():
    st.header("🤖 AI Assistant")
    st.write(
        "Diskusikan hasil eksperimen Machine Learning "
        "dengan bantuan Groq AI."
    )

    # Menyimpan percakapan sementara di memori aplikasi
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Tombol diskusi hasil eksperimen
    if st.button("💡 Diskusikan dengan AI"):
        st.session_state.messages.append({
            "role": "user",
            "content": (
                "Bantu saya menganalisis hasil eksperimen "
                "Machine Learning. Jelaskan cara membaca "
                "MAE, RMSE, R2, Accuracy, Precision, Recall, "
                "F1 Score, dan Silhouette Score. Berikan "
                "saran untuk meningkatkan model."
            )
        })

    # Menampilkan riwayat percakapan
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input pertanyaan pengguna
    pertanyaan = st.chat_input(
        "Tanyakan sesuatu tentang Machine Learning..."
    )

    if pertanyaan:
        st.session_state.messages.append({
            "role": "user",
            "content": pertanyaan
        })

    # Memproses pertanyaan baru
    if pertanyaan or (
        st.session_state.messages
        and st.session_state.messages[-1]["role"] == "user"
        and st.session_state.get("last_processed") !=
        len(st.session_state.messages)
    ):
        st.session_state.last_processed = len(
            st.session_state.messages
        )

        # Menyiapkan percakapan untuk Groq
        messages = [
            {
                "role": "system",
                "content": (
                    "Kamu adalah asisten ahli Machine Learning. "
                    "Jawab menggunakan bahasa Indonesia yang "
                    "jelas, ramah, dan mudah dipahami oleh pemula. "
                    "Bantu pengguna memahami hasil eksperimen "
                    "dan memberikan saran perbaikan."
                )
            }
        ]

        messages.extend(
            st.session_state.messages[-20:]
        )

        try:
            client = Groq(
                api_key=st.secrets["GROQ_API_KEY"]
            )

            with st.chat_message("assistant"):
                with st.spinner("Groq AI sedang berpikir..."):
                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=messages,
                        temperature=0.7
                    )

                    jawaban = response.choices[0].message.content
                    st.markdown(jawaban)

            st.session_state.messages.append({
                "role": "assistant",
                "content": jawaban
            })

        except Exception as e:
            st.error(f"Terjadi kesalahan pada Groq AI: {e}")

    # Menghapus percakapan sementara
    if st.button("🗑️ Hapus Percakapan"):
        st.session_state.messages = []
        st.session_state.last_processed = 0
        st.rerun()
