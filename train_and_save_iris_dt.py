import pickle
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42 # Fijamos la semilla para que aparezcan los mismos datos aleatorios en cada ejecución.
MODEL_PATH = Path("iris_dt_model.pkl") # Ruta donde se guardará el modelo

def main():
    iris = load_iris(as_frame=True) # Cargamos el dataset y lo convertimos en Dataframe
    X = iris.data # Características con las que vamos a predecir
    y = iris.target # Valor a predecir

    # Guardamos los nombres en columnas para un correcto manejo
    feature_names = X.columns.tolist() 
    class_names = iris.target_names.tolist()

    # Creamos el modelo y lo entrenamos
    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)

    # Guardamos todo lo necesario para predecir
    payload = {
        "model": model,
        "feature_names": feature_names,
        "class_names": class_names,
    }

    # Guardamos en un archivo .pkl
    with MODEL_PATH.open("wb") as f: # wb sirve para la escritura binaria
        pickle.dump(payload, f)

    print(f"Modelo guardado en: {MODEL_PATH.resolve()}")
    print("Features:", feature_names)
    print("Clases:", class_names)

if __name__ == "__main__":
    main()
