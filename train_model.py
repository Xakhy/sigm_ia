"""
SIGM-IA: Entrenamiento del modelo Random Forest
Genera datos sintéticos históricos y entrena el clasificador de prioridad.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os

np.random.seed(42)
N = 2000

TIPOS = [
    "Licencia de Construccion",
    "Autovaluo (PU)",
    "Certificado de Posesion",
    "Licencia de Funcionamiento",
    "Tramite SISFOH",
    "Constancia de Residencia",
    "Certificado de Defuncion",
    "Solicitud de Inspeccion",
]

AREAS = [
    "Desarrollo Urbano",
    "Rentas",
    "Registro Civil",
    "Servicios Sociales",
    "Fiscalizacion",
]

tipo_idx = np.random.randint(0, len(TIPOS), N)
area_idx = np.random.randint(0, len(AREAS), N)
docs_requeridos = np.array([5, 3, 4, 6, 4, 2, 3, 5])[tipo_idx]
docs_presentados = np.clip(docs_requeridos - np.random.randint(0, 3, N), 0, docs_requeridos)
dias_espera = np.random.randint(1, 60, N)
tramites_previos = np.random.randint(0, 10, N)
rechazos_previos = np.random.randint(0, tramites_previos + 1, N)
es_vulnerable = np.random.randint(0, 2, N)  # SISFOH
carga_area = np.random.randint(10, 100, N)

# Lógica de prioridad basada en reglas del negocio
score = (
    (docs_presentados < docs_requeridos).astype(int) * (-20) +
    (dias_espera > 30).astype(int) * 30 +
    (dias_espera > 50).astype(int) * 20 +
    es_vulnerable * 25 +
    (rechazos_previos >= 2).astype(int) * 15 +
    (tipo_idx == 0).astype(int) * 10 +  # Licencia construccion
    (tipo_idx == 4).astype(int) * 20 +  # SISFOH
    np.random.randint(-10, 10, N)        # ruido
)

def score_to_priority(s):
    if s >= 50:  return "CRITICO"
    if s >= 25:  return "ALTO"
    if s >= 0:   return "NORMAL"
    return "BAJO"

prioridad = np.array([score_to_priority(s) for s in score])

df = pd.DataFrame({
    "tipo_tramite": [TIPOS[i] for i in tipo_idx],
    "area": [AREAS[i] for i in area_idx],
    "docs_requeridos": docs_requeridos,
    "docs_presentados": docs_presentados,
    "dias_espera": dias_espera,
    "tramites_previos": tramites_previos,
    "rechazos_previos": rechazos_previos,
    "es_vulnerable": es_vulnerable,
    "carga_area": carga_area,
    "prioridad": prioridad,
})

le_tipo = LabelEncoder().fit(TIPOS)
le_area = LabelEncoder().fit(AREAS)
le_prio = LabelEncoder().fit(["BAJO", "NORMAL", "ALTO", "CRITICO"])

X = df.copy()
X["tipo_tramite"] = le_tipo.transform(X["tipo_tramite"])
X["area"] = le_area.transform(X["area"])
X_feat = X.drop("prioridad", axis=1).values
y = le_prio.transform(df["prioridad"].values)

X_train, X_test, y_train, y_test = train_test_split(X_feat, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
f1 = f1_score(y_test, y_pred, average="weighted")
print(f"F1-Score (weighted): {f1:.4f}")
print(classification_report(y_test, y_pred, target_names=le_prio.classes_))

os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/rf_prioridad.pkl")
joblib.dump(le_tipo, "model/le_tipo.pkl")
joblib.dump(le_area, "model/le_area.pkl")
joblib.dump(le_prio, "model/le_prio.pkl")
joblib.dump(TIPOS, "model/tipos.pkl")
joblib.dump(AREAS, "model/areas.pkl")
print("\nModelo guardado en model/")
