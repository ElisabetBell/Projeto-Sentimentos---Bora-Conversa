# app.py
"""
App Streamlit para demo do modelo treinado.
Rode: streamlit run app.py
"""
import os
import joblib
import streamlit as st
import pandas as pd

MODEL_PATH = os.path.join("model", "sentiment_pipeline.joblib")
RESULTS_DIR = "results"

st.set_page_config(page_title="Bora Conversar? - Sentimentos", layout="centered")
st.title("💬 Bora Conversar? — Classificador de Sentimentos")
st.write("Digite uma frase curta e veja a predição (positivo / neutro / negativo).")

if not os.path.exists(MODEL_PATH):
    st.warning("Modelo não encontrado. Rode `python train_model.py` primeiro.")
else:
    pipeline = joblib.load(MODEL_PATH)

    texto = st.text_area("Digite seu texto aqui:", height=140)
    if st.button("Analisar"):
        if not texto.strip():
            st.warning("Por favor digite algum texto.")
        else:
            pred = pipeline.predict([texto])[0]
            st.markdown("**Predição:**")
            if pred == "positivo":
                st.success("POSITIVO 😊")
            elif pred == "negativo":
                st.error("NEGATIVO 😢")
            else:
                st.info("NEUTRO 😐")

            if hasattr(pipeline, "predict_proba"):
                probs = pipeline.predict_proba([texto])[0]
                classes = pipeline.classes_
                dfp = pd.DataFrame({"classe": classes, "prob": probs})
                dfp = dfp.sort_values("prob", ascending=False).reset_index(drop=True)
                st.table(dfp)

    st.markdown("---")
    st.write("Gráficos do treino (results/):")
    if os.path.exists(RESULTS_DIR):
        imgs = [f for f in os.listdir(RESULTS_DIR) if f.endswith(".png")]
        for img in imgs:
            st.image(os.path.join(RESULTS_DIR, img), caption=img)
    else:
        st.info("Resultados não encontrados. Rode o treino para gerar gráficos.")
