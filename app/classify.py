"""Vision half of the pipeline: defect classification + severity estimate.

Runs a MobileNetV3-Small classifier (ONNX Runtime, CPU) and a simple,
documented severity heuristic (relative extent of the anomalous area).
"""
import os, sys, json, time
import numpy as np
import cv2
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QC_MODELS_DIR", os.path.join(HERE, "..", "models"))

cfg = json.load(open(os.path.join(MODELS, "labels.json")))
sev = json.load(open(os.path.join(MODELS, "severity.json")))
CLASSES = cfg["classes"]
MEAN = np.array(cfg["mean"], np.float32)
STD = np.array(cfg["std"], np.float32)
SIZE = cfg["size"]
sess = ort.InferenceSession(os.path.join(MODELS, "neu_mobilenetv3_small.onnx"),
                            providers=["CPUExecutionProvider"])


def classify(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    logits = sess.run(None, {"input": x})[0][0]
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    i = int(p.argmax())
    return CLASSES[i], float(p[i])


def defect_area_ratio(img_bgr):
    """Fraction of pixels that differ from a blurred background by more than a threshold."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), 15)
    return float((np.abs(g - bg) > sev["threshold"]).mean())


def severity(label, ratio):
    """Severity is relative to the typical extent of the SAME defect type (per-class terciles)."""
    lo, hi = sev["cutoffs"][label]
    if ratio <= lo:
        return "low"
    if ratio < hi:
        return "medium"
    return "high"


def analyze(img_bgr):
    label, conf = classify(img_bgr)
    area = defect_area_ratio(img_bgr)
    return {"defect": label, "confidence": conf, "area": area,
            "severity": severity(label, area)}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        if img is None:
            print(path, "could not be read")
            continue
        t = time.time()
        res = analyze(img)
        ms = (time.time() - t) * 1000
        print(f"{os.path.basename(path)}: {res['defect']} ({res['confidence']:.2f}), "
              f"area {res['area']:.3f}, severity {res['severity']}, {ms:.0f} ms")
