# Predicción de goles: La Serena vs U. de Chile

Ejercicio de regresión lineal (scikit-learn) que estima los goles esperados de cada
equipo a partir de estadísticas de la temporada (xG, xGA, córners, tarjetas, etc.).

Fuente de los datos: [makeyourstats.com](https://makeyourstats.com/es/football/match/la-serena-vs-universidad-chile-h2h-stats)

## Uso

```bash
pip install pandas numpy scikit-learn
python "partido de futbol/prediccion.py"
```

## Nota

El modelo se entrena con solo 2 observaciones (un equipo por fila) y 13 variables
independientes, por lo que el sistema está sobre-parametrizado y el resultado no debe
interpretarse como una predicción estadísticamente robusta; el objetivo del ejercicio
es practicar el flujo de trabajo con `scikit-learn`.
