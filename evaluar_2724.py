"""Evaluación de los detectores públicos en las escenas COCO con persona o moto."""
import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps
from experimento import BASE, CLASSES, digest, evaluate, model_faster, read, save


def preparar(anotaciones, archivo_zip, datos):
    origen = read(anotaciones)
    grupos = defaultdict(list)
    for a in origen["annotations"]:
        if a["category_id"] in CLASSES:
            grupos[a["image_id"]].append(a)
    imagenes = sorted((im for im in origen["images"] if im["id"] in grupos),
                      key=lambda im: im["id"])
    if len(imagenes) != 2724:
        raise ValueError(f"Esperaba 2724 imágenes de val2017, encontré {len(imagenes)}")
    carpeta = datos / "images" / "test"
    carpeta.mkdir(parents=True, exist_ok=True)
    cajas = []
    with ZipFile(archivo_zip) as z:
        for im in imagenes:
            w, h = im["width"], im["height"]
            with z.open("val2017/" + im["file_name"]) as f, Image.open(f) as foto:
                if foto.size != (w, h):
                    raise ValueError(im["file_name"])
                red = ImageOps.contain(foto.convert("RGB"), (BASE, BASE), Image.Resampling.BILINEAR)
            dx, dy = (BASE-red.width)//2, (BASE-red.height)//2
            sx, sy = red.width/w, red.height/h
            canvas = Image.new("RGB", (BASE, BASE), (114,114,114))
            canvas.paste(red, (dx,dy))
            nombre = Path(im["file_name"]).with_suffix(".png").name
            canvas.save(carpeta / nombre, compress_level=1)
            im.update(file_name=nombre, width=BASE, height=BASE)
            for a in grupos[im["id"]]:
                x,y,bw,bh = a["bbox"]
                cajas.append({k:a[k] for k in ("id","image_id","category_id","iscrowd")}
                             | {"bbox":[dx+x*sx,dy+y*sy,bw*sx,bh*sy],"area":a["area"]*sx*sy})
    save(datos/"test.json", {"info":{}, "images":imagenes, "annotations":cajas,
                             "categories":[{"id":k,"name":v} for k,v in CLASSES.items()]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for nombre in ("anotaciones","val_zip","pesos_yolo","pesos_faster","salida"):
        p.add_argument(nombre, type=Path)
    args = p.parse_args()
    import torch
    import torchvision
    import ultralytics
    torch.set_num_threads(4)
    datos = args.salida / "datos"
    args.salida.mkdir(parents=True, exist_ok=False)
    print("Preparando las 2724 imágenes en orden de ID...", flush=True)
    preparar(args.anotaciones, args.val_zip, datos)
    yolo = ultralytics.YOLO(str(args.pesos_yolo))
    faster = model_faster(pilot=True, weight_path=args.pesos_faster).eval()
    save(args.salida/"config.json", {"imagenes":2724,"device":"cpu","hilos":4,"entrada":BASE,
         "torch":torch.__version__,"torchvision":torchvision.__version__,"ultralytics":ultralytics.__version__,
         "anotaciones_sha256":digest(args.anotaciones),"pesos_yolo_sha256":digest(args.pesos_yolo),
         "pesos_faster_sha256":digest(args.pesos_faster),"referencia_sha256":digest(datos/"test.json")})
    evaluate(datos,args.salida,"cpu",models=(yolo,faster))
    print("Resultados guardados en", args.salida/"evidencia")


if __name__ == "__main__":
    main()
