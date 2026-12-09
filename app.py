
import streamlit as st
import pandas as pd
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Konfigurasi halaman
st.set_page_config(
    page_title="PPG Sentiment Analyzer",
    page_icon="📊",
    layout="wide"
)

MODEL_NAME = "nameofmella/indobert-ppg-sentiment"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

st.title("📊 PPG Sentiment Analyzer")
st.write(
    "Aplikasi analisis sentimen masyarakat terhadap "
    "Kebijakan Pendidikan Profesi Guru (PPG) menggunakan IndoBERT."
)

with st.spinner("Memuat model IndoBERT..."):
    tokenizer, model = load_model()

def predict_sentiment(text):
    inputs = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities))
    label = model.config.id2label[predicted_id]
    confidence = float(probabilities[predicted_id])

    return label, confidence

tab1, tab2 = st.tabs([
    "Analisis Satu Komentar",
    "Analisis Banyak Komentar"
])

with tab1:
    st.subheader("Analisis Sentimen Komentar")

    comment = st.text_area(
        "Masukkan komentar tentang kebijakan PPG:",
        placeholder="Contoh: Semoga kebijakan PPG semakin memudahkan guru..."
    )

    if st.button("Analisis Sentimen"):
        if comment.strip():
            label, confidence = predict_sentiment(comment)

            st.subheader("Hasil Prediksi")

            if label == "Positif":
                st.success(f"Sentimen: {label}")
            elif label == "Negatif":
                st.error(f"Sentimen: {label}")
            else:
                st.info(f"Sentimen: {label}")

            st.write(f"Tingkat keyakinan model: {confidence:.2%}")
        else:
            st.warning("Masukkan komentar terlebih dahulu.")

with tab2:
    st.subheader("Analisis Dataset CSV")

    uploaded_file = st.file_uploader(
        "Unggah file CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        st.write("Pratinjau dataset:")
        st.dataframe(data.head())

        if "teks" not in data.columns:
            st.error("CSV harus memiliki kolom bernama 'teks'.")
        elif st.button("Analisis Semua Komentar"):
            with st.spinner("Sedang menganalisis komentar..."):
                results = [
                    predict_sentiment(text)
                    for text in data["teks"].fillna("")
                ]

                data["hasil_sentimen"] = [
                    result[0] for result in results
                ]
                data["confidence"] = [
                    result[1] for result in results
                ]

            st.success("Analisis selesai!")

            st.dataframe(data)

            counts = data["hasil_sentimen"].value_counts()

            st.subheader("Distribusi Sentimen")
            st.bar_chart(counts)

            csv = data.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "Unduh Hasil Analisis CSV",
                data=csv,
                file_name="hasil_analisis_sentimen_ppg.csv",
                mime="text/csv"
            )

st.divider()
st.caption("Proyek Text Mining — Analisis Sentimen Kebijakan PPG")
