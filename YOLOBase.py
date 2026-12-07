import os
import gradio as gr
from ultralytics import YOLO
import cv2

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Hoy usamos el base para probar que Gradio funciona.
# Mañana cambia esta ruta por: "runs/detect/train/weights/best.pt"
RUTA_MODELO = "yolo26n.pt"
model = YOLO(RUTA_MODELO)

def detectar(img):
    if img is None:
        return None, "Por favor, sube una imagen."

    results = model.predict(source=img, conf=0.25, save=False, verbose=False)
    result = results[0]

    imagen = result.plot()
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    num_objetos = len(result.boxes)

    if num_objetos == 0:
        mensaje = "No se ha detectado ningún objeto."
    else:
        clases = [model.names[int(c)] for c in result.boxes.cls]
        mensaje = f"Se han detectado {num_objetos} objeto(s): {', '.join(clases)}."

    return imagen, mensaje

demo = gr.Interface(
    fn=detectar,
    inputs=gr.Image(type="filepath", label="Sube una imagen"),
    outputs=[
        gr.Image(label="Resultado"),
        gr.Textbox(label="¿Cuántos objetos hemos detectado?"),
    ],
    title="YOLO - Práctica III",
    description="Sube una imagen para detectar objetos"
)

if __name__ == "__main__":
    demo.launch(share=True)