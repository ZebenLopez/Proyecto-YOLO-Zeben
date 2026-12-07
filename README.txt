Práctica: Detección de Objetos con YOLO

Proyecto de visión artificial desarrollado en Python utilizando Ultralytics YOLO. 
Incluye la evaluación de modelos preentrenados sobre el dataset COCO, 
el entrenamiento (fine-tuning) sobre un dataset personalizado y 
una interfaz web interactiva en Gradio para realizar predicciones visuales.

1. Requisitos previos

    Anaconda / Miniconda: Recomendado para aislar las dependencias del proyecto.

    Python 3.11: Es imprescindible utilizar esta versión si se va a 
    entrenar con aceleración por GPU NVIDIA (versiones muy recientes como 
    Python 3.14 aún no tienen ruedas precompiladas de PyTorch con soporte CUDA).

    Hardware recomendado: GPU NVIDIA compatible con CUDA 
    (por ejemplo, serie RTX) para acelerar el entrenamiento. 
    El proyecto también es compatible con ejecución en CPU.

2. Instalación y configuración del entorno

    Abre Anaconda Prompt (o la terminal configurada con Conda) y 
    ejecuta los siguientes pasos en orden para crear un entorno limpio y funcional:

    Paso 1: Crear y activar un entorno con Python 3.11

        conda create -n yolo python=3.11 -y
        conda activate yolo


    Paso 2: Instalar PyTorch (elige una opción según tu equipo)

        Opción A — Si tienes GPU NVIDIA (Recomendado para entrenar rápido):

            pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124


        Opción B — Si vas a ejecutarlo únicamente con CPU:

            pip install torch torchvision


    Paso 3: Instalar Ultralytics, OpenCV, Gradio y soporte de imágenes

        pip install ultralytics opencv-python gradio pillow-avif-plugin


    Paso 4: Verificar la instalación y la detección de GPU

        Ejecuta el siguiente comando para confirmar que 
        todas las librerías se importan sin errores y comprobar si CUDA está activo:

        python -c "import torch, ultralytics, gradio, cv2; print('CUDA disponible:', torch.cuda.is_available(), '| Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

    (Nota para VS Code: pulsa Ctrl + Shift + P, escribe Python: 
    Select Interpreter y selecciona el intérprete correspondiente a envs\yolo\python.exe).

3. Estructura del proyecto

    Proyecto-YOLO-Zeben/
    ├── train/               # Imágenes y etiquetas (.txt) de entrenamiento
    ├── valid/               # Imágenes y etiquetas (.txt) de validación
    ├── test/                # Imágenes nuevas para pruebas finales
    ├── data.yaml            # Configuración de rutas y clases del dataset
    ├── fotoMujer.jpg        # Imagen de prueba para modelos base (COCO)
    ├── fotoCoche.jpg        # Imagen de prueba para modelos base (COCO)
    ├── fotoGato.jpg         # Imagen de prueba para modelos base (COCO)
    ├── YOLOBase.py          # Evaluación de modelos base preentrenados (COCO)
    ├── yoloEntreno.py       # Script de entrenamiento (fine-tuning) y validación
    ├── YOLOGUI.py           # Interfaz web en Gradio para inferencia visual
    ├── runs/                # Carpeta generada automáticamente con pesos (best.pt) y métricas
    └── README.md            # Documentación e instrucciones de instalación


4. Guía de ejecución

    Ejecuta siempre los scripts desde la carpeta raíz del proyecto 
    con el entorno (yolo) activado para que las rutas relativas funcionen correctamente:

    1. Probar modelos preentrenados sobre COCO (YOLOBase.py):

        python YOLOBase.py

    Evalúa los modelos base (yolo26n.pt, yolo26s.pt, yolo26m.pt) sobre las imágenes de prueba y 
    guarda los resultados visuales en runs/detect/.

    2. Entrenar el modelo personalizado (yoloEntreno.py):

        python yoloEntreno.py

    Realiza el fine-tuning con el dataset definido en data.yaml (150 o 300 épocas) y 
    guarda los pesos entrenados (best.pt y last.pt) junto con las gráficas de métricas (matriz de confusión, curva F1, pérdidas) en runs/detect/train/.

    3. Iniciar la interfaz web de pruebas (YOLOGUI.py):

        python YOLOGUI.py

    Inicia un servidor local (http://127.0.0.1:7860) y genera un enlace público temporal 
    para subir imágenes nuevas y comprobar las detecciones del modelo entrenado.

5. Solución de problemas frecuentes en Windows

    Error OMP: Error #15: Initializing libiomp5md.dll:
    Ocurre por duplicidad de librerías OpenMP en Anaconda. 
    Se soluciona incluyendo estas dos líneas al inicio del script antes de importar ultralytics o cv2:

        import os
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


    Entrenamiento bloqueado al iniciar o uso exclusivo de CPU:
    Si el entrenamiento se congela antes de la época 1 en Windows o tarda demasiado, 
    asegúrate de pasar workers=0 y device=0 dentro de model.train(...) en yoloEntreno.py:

        model.train(data="data.yaml", epochs=numEpochs, imgsz=640, batch=16, device=0, workers=0)


    Error Failed to decode frame 0: No codec available:
    Sucede si alguna imagen descargada tiene codificación .avif 
    interna renombrada a .jpg. Se soluciona instalando pillow-avif-plugin 
    (incluido en el Paso 3) o guardando de nuevo la imagen en formato JPEG estándar.

    Error FileNotFoundError al ejecutar YOLOGUI.py:
    Antes de abrir la interfaz web, debes haber completado al menos 
    un entrenamiento con yoloEntreno.py para generar el 
    archivo runs/detect/train/weights/best.pt (o actualizar la ruta en YOLOGUI.py 
    apuntando a la carpeta de entrenamiento correspondiente).