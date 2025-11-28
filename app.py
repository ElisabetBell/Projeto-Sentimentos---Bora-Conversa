import streamlit as st
import pickle

# Carrega o modelo treinado
with open("model/modelo_sentimento.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

st.title("💖 Vamos conversar - Estou aqui para te ouvir 💬")
st.write("Digite como você está se sentindo hoje e receba uma mensagem personalizada 🌷")

# Entrada do usuário
texto_usuario = st.text_area("Como você está se sentindo?", "")

if st.button("Analisar"):
    if texto_usuario.strip() == "":
        st.warning("Por favor, digite algo antes de analisar 😊")
    else:
        # Previsão do sentimento
        X_user = vectorizer.transform([texto_usuario])
        sentimento = model.predict(X_user)[0]

        st.write(f"### 🌻 Sentimento detectado: **{sentimento.capitalize()}**")

        # Respostas personalizadas
        if sentimento == "positivo":
            st.success("✨ Continue assim! Sua energia é contagiante. Mantenha o foco e siga confiante 💪")
        elif sentimento == "neutro":
            st.info("🌸 Você está em equilíbrio. Que tal fazer algo leve para alegrar seu dia?")
        else:
            st.warning("💖 Ei, respira. Está tudo bem. Você é forte e vai superar esse momento. Confie em você 🌷")