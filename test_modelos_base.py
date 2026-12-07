import time
from ultralytics import YOLO

# Lista de modelos a comparar (de más ligero/rápido a más pesado/preciso)
modelos = ["yolov8s.pt", "yolo11s.pt", "yolo26s.pt"]
imagenes = ["fotoGato.jpg", "fotoCoche.jpg", "fotoMujer.jpg"]

for nombre_modelo in modelos:
    print(f"\n--- Evaluando {nombre_modelo} ---")
    model = YOLO(nombre_modelo)
    
    inicio = time.time()
    # save=True guarda las imágenes con las cajas dibujadas en runs/detect/predict
    resultados = model.predict(source=imagenes, save=True, conf=0.25)
    fin = time.time()
    
    print(f"Tiempo total de inferencia: {fin - inicio:.3f} segundos")
    for i, r in enumerate(resultados):
        clases_detectadas = [model.names[int(c)] for c in r.boxes.cls]
        confianzas = [round(float(conf), 2) for conf in r.boxes.conf]
        print(f"  Imagen {i+1}: {list(zip(clases_detectadas, confianzas))}")