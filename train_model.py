# train_model.py
"""
Treina um classificador de sentimentos a partir de:
data/dataset_sentimentos.csv

Gera:
- model/sentiment_pipeline.joblib
- results/*.png (gráficos)
"""
import os
import re
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# Paths
DATA_PATH = os.path.join("data", "dataset_sentimentos.csv")
MODEL_DIR = "model"
RESULTS_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, encoding="utf-8").dropna(subset=["texto", "sentimento"]).reset_index(drop=True)
print(f"[i] Dataset carregado: {len(df)} linhas")

# Quick check
print("\nDistribuição de classes:\n", df["sentimento"].value_counts(), "\n")

# Split
X = df["texto"].astype(str)
y = df["sentimento"].astype(str)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_df=0.9, min_df=1, ngram_range=(1,2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Train
print("[i] Treinando modelo...")
pipeline.fit(X_train, y_train)

# Eval
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="macro")
print(f"[i] Accuracy: {acc:.4f}  |  f1_macro: {f1:.4f}")
print("\nRelatório:\n", classification_report(y_test, y_pred))

# Cross-validation
cv = cross_val_score(pipeline, X, y, cv=5, scoring="f1_macro")
print("[i] CV f1_macro:", np.round(cv, 4), "mean:", np.round(cv.mean(), 4))

# Save pipeline
model_path = os.path.join(MODEL_DIR, "sentiment_pipeline.joblib")
joblib.dump(pipeline, model_path)
print(f"[i] Pipeline salvo em: {model_path}")

# ========== Plots ==========

# 1) Distribuição de Sentimentos
plt.figure(figsize=(7,4))
order = df["sentimento"].value_counts().index
sns.countplot(data=df, x="sentimento", order=order)
plt.title("Distribuição dos Sentimentos")
plt.xlabel("Sentimento")
plt.ylabel("Quantidade")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "distribuicao_sentimentos.png"))
plt.close()

# 2) Matriz de Confusão
labels = sorted(df["sentimento"].unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="rocket")
plt.xlabel("Predito")
plt.ylabel("Real")
plt.title("Matriz de Confusão")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "matriz_confusao.png"))
plt.close()

# 3) Top palavras por coeficiente (por classe)
tfidf = pipeline.named_steps["tfidf"]
clf = pipeline.named_steps["clf"]
feature_names = tfidf.get_feature_names_out()
coefs = clf.coef_
# multiclass: coefs.shape = (n_classes, n_features)
for i, classe in enumerate(clf.classes_):
    topn = np.argsort(coefs[i])[-15:]
    top_feats = [(feature_names[j], coefs[i][j]) for j in topn[::-1]]
    feats, weights = zip(*top_feats)
    plt.figure(figsize=(6,4))
    y_pos = range(len(feats))
    plt.barh(y_pos, weights[::-1])
    plt.yticks(y_pos, feats[::-1])
    plt.title(f"Top palavras - {classe}")
    plt.xlabel("Coeficiente")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"top_words_{classe}.png"))
    plt.close()

# 4) Top palavras por frequência (geral)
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
plt.title("Top 15 Palavras (frequência)")
plt.xlabel("Frequência")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "frequencia_palavras.png"))
plt.close()

print(f"[i] Gráficos salvos em: {RESULTS_DIR}")
print("[✓] Treinamento finalizado.")
