from collections import Counter, defaultdict

import csv, hashlib, json, time

from pathlib import Path

CLASSES = {1: "person", 4: "motorcycle"}

SEED = 42

BASE = 640

NAMES = ("yolo11n", "fasterrcnn")

FLOOR = 0.001

NMS = 0.70

MAX_DET = 100

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def rows(path, items):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)

def model_faster(pretrained=False, pilot=False, weight_path=None):
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights, fasterrcnn_mobilenet_v3_large_320_fpn)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=weights, weights_backbone=None, min_size=BASE, max_size=BASE,
        box_score_thresh=FLOOR, box_nms_thresh=NMS, box_detections_per_img=MAX_DET,
        trainable_backbone_layers=6 if pretrained else None)
    if not pretrained:
        import torch
        from torchvision.ops.misc import FrozenBatchNorm2d
        for parent in model.backbone.modules():
            for key, child in parent.named_children():
                if isinstance(child, torch.nn.BatchNorm2d):
                    setattr(parent, key, FrozenBatchNorm2d(child.num_features))
    if pilot:
        import torch
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        return model
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 3)
    return model

def image_tensor(path):
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB")).float()/255

def iou(a, b):
    x = max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))
    y = max(0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
    return x*y/(a[2]*a[3]+b[2]*b[3]-x*y) if x*y else 0.0

def inference(name, model, data, split, device, warmup=0, pilot=False):
    import torch
    from PIL import Image

    def predict(path):
        if name == "yolo11n":
            with Image.open(path) as image:
                image = image.convert("RGB")
            p = model.predict(image, imgsz=BASE, conf=FLOOR, iou=NMS, max_det=MAX_DET,
                              device=device, verbose=False)[0].boxes.data.cpu().tolist()
        else:
            result = model([image_tensor(path).to(device)])[0]
            p = [box+[score, label-1] for box,score,label in zip(
                result["boxes"].cpu().tolist(), result["scores"].cpu().tolist(),
                result["labels"].cpu().tolist())]
        if pilot:
            # YOLO has contiguous IDs, Torchvision retains sparse COCO IDs minus one here.
            mapping = {0: 0, 3: 1}
            p = [box[:5]+[mapping[int(box[5])]] for box in p if int(box[5]) in mapping]
        return p

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    gt = read(data / f"{split}.json")
    predictions, latencies = [], []
    with torch.inference_mode():
        if warmup:
            path = data / "images" / split / gt["images"][0]["file_name"]
            for _ in range(warmup):
                predict(path)
        for index, im in enumerate(gt["images"], start=1):
            path = data / "images" / split / im["file_name"]
            sync()
            before = time.perf_counter()
            boxes = predict(path)
            sync()
            latencies.append((time.perf_counter()-before)*1000)
            if index % 250 == 0 or index == len(gt["images"]):
                print(f"{name}: {index}/{len(gt['images'])}", flush=True)
            for x,y,X,Y,score,cls in boxes:
                if X > x and Y > y:
                    predictions.append({"image_id": im["id"], "category_id": list(CLASSES)[int(cls)],
                                        "bbox": [x,y,X-x,Y-y], "score": score})
    return predictions, latencies

def coco(path, predictions):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(path))
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]
    valid = precision[precision >= 0]
    per_class = {}
    for idx, label in enumerate(CLASSES.values()):
        values = precision[0,:,idx]
        per_class[label] = float(np.mean(values[values >= 0])) if (values >= 0).any() else None
    vals = [value for value in per_class.values() if value is not None]
    return float(np.mean(valid)), sum(vals)/len(vals), per_class, precision[0]

def matrix(gt, predictions, threshold):
    import numpy as np
    obj, det = defaultdict(list), defaultdict(list)
    for item in gt:
        obj[item["image_id"]].append(item)
    for item in predictions:
        if item["score"] >= threshold:
            det[item["image_id"]].append(item)
    confusion = np.zeros((3,3), dtype=int)
    index = {c:i for i,c in enumerate(CLASSES)}
    for image in obj.keys() | det.keys():
        truth = obj[image]
        remaining = set(range(len(truth)))
        for pred in sorted(det[image], key=lambda item: -item["score"]):
            best = max(sorted(remaining), key=lambda j: iou(pred["bbox"], truth[j]["bbox"]),
                       default=None)
            x = index[pred["category_id"]]
            if best is not None and iou(pred["bbox"], truth[best]["bbox"]) >= 0.5:
                confusion[index[truth[best]["category_id"]],x] += 1
                remaining.remove(best)
            else:
                confusion[2,x] += 1
        for j in remaining:
            confusion[index[truth[j]["category_id"]],2] += 1
    return confusion

def operating(matrix):
    result = []
    for i in range(2):
        tp = int(matrix[i,i])
        p = tp/max(1, int(matrix[:,i].sum()))
        r = tp/max(1, int(matrix[i,:].sum()))
        result.append((p,r,2*p*r/(p+r) if p+r else 0))
    return result

def evaluate(data, run, device, models):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import roc_curve, auc
    test = read(data/"test.json")
    out = run / "evidencia"
    out.mkdir()
    summary, class_rows, latencies_rows, scenario_rows = [], [], [], []
    fig_roc, roc_ax = plt.subplots(1,2,figsize=(10,4))
    fig_pr, pr_ax = plt.subplots(1,2,figsize=(10,4))
    for name, model in zip(NAMES, models):
        best = 0.25
        predictions, latency = inference(name,model,data,"test",device,warmup=20,pilot=True)
        cm = matrix(test["annotations"],predictions,best)
        save(out/f"{name}_test_pred.json",predictions)
        fig, ax = plt.subplots(figsize=(5,4))
        ax.imshow(cm,cmap="Blues")
        titles = [*CLASSES.values(),"fondo"]
        ax.set(xticks=range(3),yticks=range(3),xticklabels=titles,yticklabels=titles,
               xlabel="Predicción",ylabel="Referencia",title=name)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(cm[i,j]) if (i,j)!=(2,2) else "—",ha="center",va="center",
                        color="white" if cm[i,j] > cm.max()/2 else "black")
        fig.tight_layout()
        fig.savefig(out/f"{name}_matriz.png",dpi=200)
        plt.close(fig)
        rows(out/f"{name}_matriz.csv", [
            {"real":label, **{col: (None if (i,j)==(2,2) else int(cm[i,j]))
             for j,col in enumerate(titles)}} for i,label in enumerate(titles)])
        ap, ap50, per_class, pr = coco(data/"test.json",predictions)
        motorcycle_per_image = Counter(a["image_id"] for a in test["annotations"]
                                       if a["category_id"]==4)
        for label, ids in (
                ("moto_presente",{im for im,n in motorcycle_per_image.items() if n}),
                ("moto_multiple",{im for im,n in motorcycle_per_image.items() if n>1}),
                ("sin_moto",{im["id"] for im in test["images"] if not motorcycle_per_image[im["id"]]})):
            subset = matrix([a for a in test["annotations"] if a["image_id"] in ids],
                            [p for p in predictions if p["image_id"] in ids],best)
            scenario_rows.append({"model":name,"scenario":label,"n_images":len(ids),
                                  "motorcycle_tp":int(subset[1,1]),
                                  "motorcycle_fp":int(subset[:,1].sum()-subset[1,1]),
                                  "motorcycle_fn":int(subset[1,:].sum()-subset[1,1])})
        rates = operating(cm)
        for i, (category,label) in enumerate(CLASSES.items()):
            positives = {a["image_id"] for a in test["annotations"] if a["category_id"]==category}
            scores = defaultdict(float)
            for pred in predictions:
                if pred["category_id"]==category:
                    im = pred["image_id"]
                    scores[im] = max(scores[im],pred["score"])
            ids = [im["id"] for im in test["images"]]
            fpr,tpr,score_threshold = roc_curve([im in positives for im in ids],
                                                [scores[im] for im in ids])
            roc_ax[i].plot(fpr,tpr,label=f"{name} ({auc(fpr,tpr):.3f})")
            rows(out/f"{name}_{label}_roc.csv",[
                {"fpr":x,"tpr":y,"threshold":s} for x,y,s in zip(fpr,tpr,score_threshold)])
            pr_ax[i].plot(np.linspace(0,1,101),pr[:,i],label=name)
            class_rows.append({"model":name,"class":label,"ap50":per_class[label],
                               "auc_presence":auc(fpr,tpr),"precision":rates[i][0],
                               "recall":rates[i][1],"f1":rates[i][2]})
        summary.append({"model":name,"threshold":best,"map50_95":ap,"map50":ap50,
                        **dict(zip(("precision_macro","recall_macro","f1_macro"),np.mean(rates,axis=0))),
                        "mean_ms":np.mean(latency),"p95_ms":np.percentile(latency,95),
                        "fps_serial":1000/np.mean(latency)})
        latencies_rows.extend({"model":name,"image_id":im["id"],"ms":ms}
                              for im,ms in zip(test["images"],latency))
        example = next(im for im in test["images"] if motorcycle_per_image[im["id"]])
        from PIL import Image, ImageDraw
        with Image.open(data/"images/test"/example["file_name"]) as src:
            demo = src.copy()
        draw = ImageDraw.Draw(demo)
        for p in predictions:
            if p["image_id"]==example["id"] and p["score"]>=best:
                x,y,w,h = p["bbox"]
                draw.rectangle([x,y,x+w,y+h],outline="yellow",width=3)
                draw.text((x,y),f"{CLASSES[p['category_id']]} {p['score']:.2f}",fill="yellow",
                          stroke_width=1,stroke_fill="black")
        demo.save(out/f"{name}_demo.png")
    for i,label in enumerate(CLASSES.values()):
        roc_ax[i].plot([0,1],[0,1],":",color="gray")
        roc_ax[i].set(title=label,xlabel="Tasa de falsos positivos",ylabel="Sensibilidad")
        pr_ax[i].set(title=label,xlabel="Recall",ylabel="Precisión interpolada a IoU 0,50")
        roc_ax[i].legend(fontsize=7)
        pr_ax[i].legend(fontsize=7)
    for fig,path in ((fig_roc,"roc_presencia.png"),(fig_pr,"precision_recall.png")):
        fig.tight_layout()
        fig.savefig(out/path,dpi=200)
        plt.close(fig)
    rows(out/"resultados.csv",summary)
    rows(out/"resultados_clase.csv",class_rows)
    rows(out/"escenarios.csv",scenario_rows)
    rows(out/"latencias.csv",latencies_rows)
