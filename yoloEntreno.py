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
    model.train(data="data.yaml", epochs=numEpochs, imgsz=640, batch=16, device=0, workers=0)

    # 2) Probar con las fotos de test
    results = model.predict(source="test/images", conf=0.25, show=True, save=True)

    # img = cv2.resize(results[0].plot(), (640, 640))
    # cv2.imshow("Prediccion YOLO", img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

if __name__ == "__main__":
    main()