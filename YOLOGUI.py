import os
import gradio as gr
from ultralytics import YOLO
import cv2

# Evita el error OMP: Error #15 en Windows si usas Anaconda
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Ajusta estas rutas a las carpetas exactas que te haya creado runs/detect/
RUTAS_MODELOS = {
    "Mi Modelo (150 épocas)": "runs/detect/train-8/weights/best.pt",
    "Mi Modelo (200 épocas)": "runs/detect/train-9/weights/best.pt",
    # "Modelo Otra Pareja": "modelo_companeros/best.pt", # Descomenta cuando os lo paséis
}

# Caché para no recargar el modelo en cada foto
modelos_cargados = {}

def obtener_modelo(nombre_opcion):
    ruta = RUTAS_MODELOS[nombre_opcion]
    if not os.path.exists(ruta):
        return None, ruta
    if ruta not in modelos_cargados:
        modelos_cargados[ruta] = YOLO(ruta)
    return modelos_cargados[ruta], ruta

def detectar(img, nombre_modelo, confianza):
    if img is None:
        return None, "Por favor, sube una imagen primero."

    model, ruta = obtener_modelo(nombre_modelo)
    if model is None:
        return None, f"❌ No se encuentra el archivo: {ruta}. Revisa el nombre de la carpeta en runs/detect/."

    # Predicción con la confianza elegida en la interfaz
    results = model.predict(source=img, conf=confianza, save=False, verbose=False)
    result = results[0]

    # Dibujar cajas y pasar de BGR (OpenCV) a RGB (Gradio)
    imagen = result.plot()
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    num_objetos = len(result.boxes)

    if num_objetos == 0:
        mensaje = "No se ha detectado ningún objeto con ese umbral de confianza."
    else:
        clases = [model.names[int(c)] for c in result.boxes.cls]
        confs = [f"{float(c)*100:.1f}%" for c in result.boxes.conf]
        detalle = ", ".join([f"{cl} ({cf})" for cl, cf in zip(clases, confs)])
        mensaje = f"Se han detectado {num_objetos} objeto(s): {detalle}"

    return imagen, mensaje

# Interfaz Gradio
demo = gr.Interface(
    fn=detectar,
    inputs=[
        gr.Image(type="filepath", label="Sube una imagen de prueba"),
        gr.Dropdown(
            choices=list(RUTAS_MODELOS.keys()),
            value=list(RUTAS_MODELOS.keys())[0],
            label="Selecciona el modelo entrenado (.pt)"
        ),
        gr.Slider(minimum=0.10, maximum=0.95, value=0.25, step=0.05, label="Confianza mínima")
    ],
    outputs=[
        gr.Image(label="Resultado de la detección"),
        gr.Textbox(label="Detecciones encontradas"),
    ],
    title="Detector YOLO - Práctica III",
    description="Sube fotos nuevas (que no estén en train/valid) para testear tus modelos entrenados."
)

if __name__ == "__main__":
    demo.launch(share=True)