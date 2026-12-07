import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
from ultralytics import YOLO
import cv2
from ultralytics import YOLO

def main():
    modeloEntrenado = "yolo26n.pt"
    numEpochs = 200

    model = YOLO(modeloEntrenado)

    # 1) Entrenar con el data.yaml descargado
    # model.train(data="data.yaml", epochs=numEpochs, imgsz=640, batch=-1)

    model.train(
    data="data.yaml",    # Archivo de configuración con las rutas de train/valid, número de clases (nc) y sus nombres
    epochs=numEpochs,    # Número de pasadas completas que hará la red por todo el dataset para ajustar sus pesos
    imgsz=640,           # Redimensiona todas las imágenes de entrada a un cuadrado de 640x640 píxeles antes de procesarlas
    batch=16,            # Cantidad de imágenes procesadas a la vez en la memoria VRAM de la GPU antes de actualizar los pesos
    device=0,            # Fuerza el uso de la primera tarjeta gráfica dedicada (CUDA:0 / RTX 4060) en lugar de la CPU
    workers=0            # Desactiva los subprocesos paralelos al cargar imágenes para evitar bloqueos de memoria en Windows
)

if __name__ == "__main__":
    main()