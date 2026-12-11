# Proyecto de Seminario I

Evaluación de YOLO11n y Faster R-CNN en las 2 724 imágenes de COCO val2017 con personas o motocicletas anotadas.

## Ejecución

Desde esta carpeta:

~~~powershell
python -m pip install -r requirements.txt
python generar_graficas.py
~~~

El script abre la gráfica y guarda roc_presencia.png. Lee las anotaciones y las predicciones de los dos detectores desde datos/predicciones_y_referencia.zip. Para cada imagen toma la confianza máxima de cada clase, o cero si el modelo no la detectó. Con esos valores calcula las curvas ROC y el AUC de presencia. La inferencia ya está registrada en los JSON.
