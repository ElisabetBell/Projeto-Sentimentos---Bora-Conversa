# gerar_graficos.py
"""
Gera apenas os gráficos a partir de data/dataset_sentimentos.csv
Salva em ./results/
"""
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = os.path.join("data", "dataset_sentimentos.csv")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, encoding="utf-8").dropna(subset=["texto", "sentimento"])

# Distribuição
plt.figure(figsize=(7,4))
order = df["sentimento"].value_counts().index
sns.countplot(data=df, x="sentimento", order=order)
plt.title("Distribuição dos Sentimentos")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "distribuicao_sentimentos.png"))
plt.close()

# Limpeza simples e frequência
def limpar_texto(t):
    t = str(t).lower()
    t = re.sub(r"[^a-záéíóúãõâêôç0-9 ]", " ", t)
    return t

df["texto_limpo"] = df["texto"].apply(limpar_texto)
todas = " ".join(df["texto_limpo"]).split()
cont = Counter(todas)
palavras, freq = zip(*cont.most_common(15))

plt.figure(figsize=(8,6))
sns.barplot(x=list(freq), y=list(palavras))
plt.title("Top 15 Palavras Mais Frequentes")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "frequencia_palavras.png"))
plt.close()

print(f"[✓] Gráficos gerados em: {RESULTS_DIR}")
