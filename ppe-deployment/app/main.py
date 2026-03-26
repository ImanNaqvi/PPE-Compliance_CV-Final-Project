from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import onnxruntime as ort
import io
from pathlib import Path
from typing import List, Dict, Any

app = FastAPI(title="PPE Compliance API")

MODEL_PATH = Path("weights/best.onnx")
CLASS_NAMES = ["person", "glasses", "gloves", "shoes", "safety-vest", "helmet"]
INPUT_SIZE = 640

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def letterbox_image(image: Image.Image, new_size: int = 640, color=(114, 114, 114)):
    orig_w, orig_h = image.size
    scale = min(new_size / orig_w, new_size / orig_h)

    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))

    resized = image.resize((resized_w, resized_h))
    canvas = Image.new("RGB", (new_size, new_size), color)

    pad_x = (new_size - resized_w) // 2
    pad_y = (new_size - resized_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    return canvas, scale, pad_x, pad_y, orig_w, orig_h


def preprocess_image(image_bytes: bytes, size: int = INPUT_SIZE):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    letterboxed, scale, pad_x, pad_y, orig_w, orig_h = letterbox_image(image, size)

    arr = np.array(letterboxed).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    arr = np.expand_dims(arr, axis=0)

    meta = {
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "orig_w": orig_w,
        "orig_h": orig_h,
    }
    return image, arr, meta


def iou(box_a, box_b):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def overlap_ratio(box_a, box_b):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter_area / area_b if area_b > 0 else 0.0


def non_max_suppression(detections: List[Dict[str, Any]], iou_threshold: float = 0.45):
    detections = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept = []

    while detections:
        best = detections.pop(0)
        kept.append(best)
        remaining = []
        for det in detections:
            same_class = det["class_name"] == best["class_name"]
            overlap = iou(det["box"], best["box"])
            if same_class and overlap > iou_threshold:
                continue
            remaining.append(det)
        detections = remaining

    return kept


def decode_yolo_output(
    output: np.ndarray,
    meta: dict,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
):
    preds = output[0].T  # (8400, 10)

    scale = meta["scale"]
    pad_x = meta["pad_x"]
    pad_y = meta["pad_y"]
    orig_w = meta["orig_w"]
    orig_h = meta["orig_h"]

    detections = []

    for pred in preds:
        cx, cy, w, h = pred[:4]
        class_scores = pred[4:]

        class_id = int(np.argmax(class_scores))
        conf = float(class_scores[class_id])

        if conf < conf_threshold:
            continue

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        x1 = max(0.0, min(x1, orig_w))
        y1 = max(0.0, min(y1, orig_h))
        x2 = max(0.0, min(x2, orig_w))
        y2 = max(0.0, min(y2, orig_h))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "conf": round(conf, 4),
            "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        })

    return non_max_suppression(detections, iou_threshold=iou_threshold)


def associate_to_person(person_box, det_box):
    return overlap_ratio(person_box, det_box) >= 0.1 or iou(person_box, det_box) >= 0.02


def check_compliance(person_box, detections, conf_threshold=0.25):
    """
    Final stable demo logic:

    Required PPE (helmet + vest) must:
    - be associated with person
    - pass higher confidence threshold
    - fall in correct body region

    Optional PPE still tracked normally.
    """

    px1, py1, px2, py2 = person_box
    p_h = py2 - py1

    compliance = {
        "helmet": False,
        "safety-vest": False,
        "glasses": False,
        "gloves": False,
        "shoes": False,
    }

    for det in detections:
        cls = det["class_name"]
        conf = det["conf"]
        dbox = det["box"]

        if cls == "person":
            continue

        # Must belong to this worker (tightened to reduce background false associations)
        if overlap_ratio(person_box, dbox) < 0.05 and iou(person_box, dbox) < 0.05:
            continue

        dcx = (dbox[0] + dbox[2]) / 2
        dcy = (dbox[1] + dbox[3]) / 2

        # -------- REQUIRED PPE --------

        if cls == "helmet":
            # Lowered conf threshold; top 50% of person (handles close-ups/partial crops)
            if conf > 0.35 and dcy <= py1 + p_h * 0.50:
                compliance["helmet"] = True

        elif cls == "safety-vest":
            # Lowered conf; expanded zone to top 90% to handle close-up/cropped images
            # where torso fills most of the frame
            if conf > 0.35 and dcy <= py1 + p_h * 0.90:
                compliance["safety-vest"] = True

        # -------- OPTIONAL PPE --------

        elif cls == "glasses":
            if conf > 0.3:
                compliance["glasses"] = True

        elif cls == "gloves":
            if conf > 0.3:
                compliance["gloves"] = True

        elif cls == "shoes":
            if conf > 0.3:
                compliance["shoes"] = True

    required_present = compliance["helmet"] and compliance["safety-vest"]

    verdict = "COMPLIANT" if required_present else "NON-COMPLIANT"
    color = "#59A14F" if required_present else "#E15759"

    missing_required = [k for k in ["helmet", "safety-vest"] if not compliance[k]]
    missing_optional = [k for k in ["glasses", "gloves", "shoes"] if not compliance[k]]

    return {
        "compliance": compliance,
        "verdict": verdict,
        "color": color,
        "missing_required_ppe": missing_required,
        "missing_optional_ppe": missing_optional,
        "required_present": required_present,
        "person_box": [round(v, 2) for v in person_box],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
):
    try:
        image_bytes = await file.read()
        _, x, meta = preprocess_image(image_bytes)

        outputs = session.run(None, {input_name: x})
        detections = decode_yolo_output(
            outputs[0],
            meta=meta,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        persons = [d for d in detections if d["class_name"] == "person"]
        worker_results = [check_compliance(p["box"], detections, conf_threshold) for p in persons]

        n_compliant = sum(1 for w in worker_results if w["required_present"])
        n_non_compliant = len(worker_results) - n_compliant
        compliance_rate = round((n_compliant / len(worker_results)) * 100, 2) if worker_results else 0.0

        response = {
            "filename": file.filename,
            "image_size": {"width": meta["orig_w"], "height": meta["orig_h"]},
            "thresholds": {
                "confidence": conf_threshold,
                "iou_nms": iou_threshold,
            },
            "detections": detections,
            "workers": worker_results,
            "site_summary": {
                "total_workers": len(worker_results),
                "compliant": n_compliant,
                "non_compliant": n_non_compliant,
                "compliance_rate_pct": compliance_rate,
                "rule_definition": "Required PPE = helmet + safety-vest; glasses, gloves, and shoes treated as optional indicators.",
            },
        }

        return JSONResponse(response)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Inference failed",
                "details": str(e),
            },
        )