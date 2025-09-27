import warnings

warnings.filterwarnings("ignore")  # 🔹 Ignorar advertencias

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# ------------------------------------------
# Predicción de goles: La Serena vs U. de Chile
# Fuente: https://makeyourstats.com/es/football/match/la-serena-vs-universidad-chile-h2h-stats
# ------------------------------------------

# 1️⃣ Datos de los equipos
data = {
    "Equipo": ["LaSerena", "UChile"],
    "Goles_previos": [0.8, 1.6],
    "Goles_recibidos": [2.4, 0.8],
    "xG": [1.39, 1.55],
    "xGA": [2.19, 1.13],
    "Corners": [5.4, 4.2],
    "Tarjetas": [2.2, 3.2],
    "Porteria_cero": [0, 1],
    "Goles_Totales": [25, 44],
    "Goles_Concedidos": [41, 22],
    "Asistencias": [17, 26],
    "Victorias": [5, 12],
    "Empates": [4, 2],
    "Derrotas": [13, 7],
    "PTS": [19, 38],
}

df = pd.DataFrame(data)

# 2️⃣ Variables independientes y dependiente
X = df[
    [
        "Goles_recibidos",
        "xG",
        "xGA",
        "Corners",
        "Tarjetas",
        "Porteria_cero",
        "Goles_Totales",
        "Goles_Concedidos",
        "Asistencias",
        "Victorias",
        "Empates",
        "Derrotas",
        "PTS",
    ]
]
y = df["Goles_previos"]

# 3️⃣ Modelo
model = LinearRegression()
model.fit(X, y)

# 4️⃣ Predicciones para el próximo partido
X_new_LaSerena = np.array([[2.4, 1.39, 2.19, 5.4, 2.2, 0, 25, 41, 17, 5, 4, 13, 19]])
X_new_UChile = np.array([[0.8, 1.55, 1.13, 4.2, 3.2, 1, 44, 22, 26, 12, 2, 7, 38]])

pred_LaSerena = round(model.predict(X_new_LaSerena)[0])
pred_UChile = round(model.predict(X_new_UChile)[0])

# 5️⃣ Mostrar resultado limpio
print(
    f"Predicción final del partido:\nLa Serena {pred_LaSerena} - U. de Chile {pred_UChile}"
)
