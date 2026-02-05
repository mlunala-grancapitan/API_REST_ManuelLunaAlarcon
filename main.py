import pickle
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path("iris_dt_model.pkl") # Archivo donde está almacenado el modelo

#
class IrisPredictionResponse(BaseModel):
    predicted_class_id: int = Field(..., description="Índice de clase predicha")
    predicted_class_name: str = Field(..., description="Nombre de la clase predicha")
    probabilities: List[float] = Field(..., description="Probabilidades por clase (mismo orden que class_names)")
    class_names: List[str] = Field(..., description="Lista de nombres de clase (orden del modelo)")

# Función para cargar el modelo
def load_model():
    if not MODEL_PATH.exists(): # Paramos todo en caso de que el modelo no exista
        raise FileNotFoundError(
            f"No existe {MODEL_PATH}. Ejecuta antes: python train_and_save_iris_dt.py"
        )
    with MODEL_PATH.open("rb") as f: # Se abre el archivo y se construye el onjeto python
        payload = pickle.load(f)
    return payload["model"], payload["feature_names"], payload["class_names"]

# Cargamnos el modelo al arrancar el servidor
model, feature_names, class_names = load_model()

# Creamos la app FastAPI
app = FastAPI(
    title="Iris Decision Tree API",
    version="1.0.0",
    description="API para predecir la especie de Iris a partir de sépalo y pétalo usando un árbol de decisión.",
)

# Configuramos el mecanismo de seguridad CORS (para poder llamar desde tu HTML en otro puerto) 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],         
    allow_credentials=False,
    allow_methods=["GET"], # Solo lo dejamos en GET para únicamente recibir la información
    allow_headers=["*"],
)

# Comprobamos si la API está viva
@app.get("/health")
def health():
    return {"status": "ok"}

# Se define la URL y la respuesta
@app.get("/api/v1/iris/predict", response_model=IrisPredictionResponse)

# Función encargada de recibir, predecir y enviar los resultados de la predicción.
def predict_iris( 
    sepal_length: float = Query(..., description="Longitud del sépalo (cm)"),
    sepal_width: float = Query(..., description="Ancho del sépalo (cm)"),
    petal_length: float = Query(..., description="Longitud del pétalo (cm)"),
    petal_width: float = Query(..., description="Ancho del pétalo (cm)"),
):
    x = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float) # Preparación de los datos enviados

    pred_id = int(model.predict(x)[0]) # Predecimos el modelo
    proba = model.predict_proba(x)[0].tolist() # Cálculamos las probabilidades
    pred_name = class_names[pred_id]

    # Devolvemos la respuesta
    return {
        "predicted_class_id": pred_id,
        "predicted_class_name": pred_name,
        "probabilities": proba,
        "class_names": class_names,
    }
