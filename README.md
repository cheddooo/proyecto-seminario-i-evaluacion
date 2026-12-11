# Proyecto de Seminario I

Evaluación de YOLO11n y Faster R-CNN en las 2 724 imágenes de COCO val2017 con personas o motocicletas anotadas.

## Ejecución

Desde esta carpeta:

~~~powershell
python -m pip install -r requirements.txt
python generar_graficas.py
~~~

El script abre la gráfica y guarda roc_presencia.png. Lee las anotaciones y las predicciones de los dos detectores desde datos/predicciones_y_referencia.zip. Para cada imagen toma la confianza máxima de cada clase, o cero si el modelo no la detectó. Con esos valores calcula las curvas ROC y el AUC de presencia. La inferencia ya está registrada en los JSON.

## Ejecutar los dos detectores desde las imágenes

Los archivos de entrada se descargan desde [Imágenes y pesos de la evaluación](https://github.com/cheddooo/proyecto-seminario-i-evaluacion/releases/tag/datos-v1). Descarga los cuatro archivos en la carpeta del proyecto. imagenes_2724.zip contiene las fotografías originales de COCO con sus nombres de val2017. Las fuentes y los identificadores de licencia están en datos/imagenes.csv y en las anotaciones oficiales. Los dos archivos de pesos son los publicados por Ultralytics y Torchvision.

Con Python 3.12, desde la carpeta del proyecto, ejecuta:

~~~powershell
python -m pip install -r requirements-evaluacion.txt
python evaluar_2724.py instances_val2017.json imagenes_2724.zip yolo11n.pt fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth corrida_2724
~~~

Usa un nombre de salida nuevo para cada corrida. evaluar_2724.py prepara las imágenes y carga los modelos. experimento.py ejecuta cada detector en CPU, registra las cajas y los tiempos por imagen y calcula las métricas. Al terminar puedes abrir corrida_2724/evidencia/roc_presencia.png. Allí también quedan predicciones por modelo, latencias y tablas CSV. Los hashes de los pesos y las anotaciones originales figuran en datos/config.json.
