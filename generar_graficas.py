"""Curvas ROC de presencia en COCO val2017 a partir de las detecciones guardadas."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve

BASE = Path(__file__).resolve().parent
CLASES = {1: "Persona", 4: "Motocicleta"}
MODELOS = {"yolo11n": "YOLO11n", "fasterrcnn": "Faster R-CNN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sin-ventana", action="store_true")
    args = parser.parse_args()
    figura, ejes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    with ZipFile(BASE / "datos/predicciones_y_referencia.zip") as archivos:
        referencia = json.loads(archivos.read("test.json"))
        ids = [imagen["id"] for imagen in referencia["images"]]
        if len(ids) != 2724 or len(set(ids)) != len(ids):
            raise ValueError("Se esperaban 2724 imágenes distintas.")
        reales = {clase: set() for clase in CLASES}
        for anotacion in referencia["annotations"]:
            reales[anotacion["category_id"]].add(anotacion["image_id"])
        print(f"Imágenes evaluadas: {len(ids)}")
        for nombre, etiqueta in MODELOS.items():
            scores = {clase: dict.fromkeys(ids, 0.0) for clase in CLASES}
            for pred in json.loads(archivos.read(f"{nombre}_test_pred.json")):
                por_imagen = scores[pred["category_id"]]
                imagen = pred["image_id"]
                por_imagen[imagen] = max(por_imagen[imagen], pred["score"])
            for eje, (clase, texto) in zip(ejes, CLASES.items()):
                fpr, tpr, _ = roc_curve([i in reales[clase] for i in ids],
                                        [scores[clase][i] for i in ids])
                area = auc(fpr, tpr)
                eje.plot(fpr, tpr, label=f"{etiqueta} (AUC {area:.4f})")
                print(f"{etiqueta} · {texto}: AUC {area:.4f}")
    for eje, clase in zip(ejes, CLASES.values()):
        eje.plot([0, 1], [0, 1], ":", color="gray")
        eje.set(title=clase, xlabel="Tasa de falsos positivos")
        eje.legend(loc="lower right")
    ejes[0].set_ylabel("Sensibilidad")
    figura.suptitle("Presencia de personas y motocicletas en 2 724 imágenes de COCO")
    figura.tight_layout()
    salida = BASE / "roc_presencia.png"
    figura.savefig(salida, dpi=200)
    print("Gráfica guardada en", salida)
    if not args.sin_ventana:
        if os.name == "nt" and plt.get_backend().lower() == "agg":
            os.startfile(salida)
        else:
            plt.show()
    plt.close(figura)


if __name__ == "__main__":
    main()
