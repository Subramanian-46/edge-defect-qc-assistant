"""Train the NEU surface-defect classifier and export everything the Pi needs.

Consolidated from the Colab cells used during development. Run it in Google
Colab (T4 GPU) or on any machine with PyTorch:

    python training/train_neu_classifier.py --zip /content/archive.zip --out outputs

Outputs (copy these three files into ../models/):
    neu_mobilenetv3_small.onnx   the classifier
    labels.json                  class names + input size + normalisation
    severity.json                per-class severity cut-offs (our own heuristic)

Notes
* Model: torchvision MobileNetV3-Small, ImageNet weights, new 6-class head.
* Split: NEU images are sequential crops of the same steel strips, so a plain
  random split leaks near-duplicates. We keep neighbouring image numbers
  together (groups of 10) with GroupShuffleSplit. This is an approximation,
  so the reported accuracy is still somewhat optimistic.
* Severity: NEU has NO severity labels. Severity is a rule we define (see
  calibrate_severity): the share of pixels deviating from a blurred background,
  compared with the terciles of the same defect class.
"""
import argparse, collections, copy, glob, json, os, re, sys, zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface",
           "rolled-in_scale", "scratches"]
WORDS = [("craz", 0), ("incl", 1), ("patch", 2), ("pit", 3),
         ("rolled", 4), ("scratch", 5)]
ABBR = {"cr": 0, "in": 1, "pa": 2, "ps": 3, "rs": 4, "sc": 5}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = 224


def label_of(path):
    folder = os.path.basename(os.path.dirname(path)).lower()
    name = os.path.basename(path).lower()
    for text in (folder, name):
        for word, idx in WORDS:
            if word in text:
                return idx
    m = re.match(r"([a-z]+)[_\-\s]*\d", name)
    if m and m.group(1) in ABBR:
        return ABBR[m.group(1)]
    return None


def index_images(root):
    files = []
    for ext in ("bmp", "jpg", "jpeg", "png"):
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    seen, items = set(), []
    for p in sorted(files):
        lab = label_of(p)
        if lab is None:
            continue
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        if (lab, stem) in seen:
            continue
        seen.add((lab, stem))
        nums = re.findall(r"\d+", stem)
        n = int(nums[-1]) if nums else len(items)
        items.append((p, lab, f"{lab}_{n // 10}"))
    return items


class DS(Dataset):
    def __init__(self, items, idx, tf):
        self.data = [(Image.open(items[i][0]).convert("RGB"), items[i][1]) for i in idx]
        self.tf = tf

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img, y = self.data[i]
        return self.tf(img), y


def train(items, tr_idx, va_idx, epochs, device):
    train_tf = T.Compose([T.Resize((SIZE, SIZE)), T.RandomHorizontalFlip(),
                          T.RandomVerticalFlip(), T.RandomRotation(10),
                          T.ColorJitter(0.2, 0.2), T.ToTensor(),
                          T.Normalize(MEAN, STD)])
    val_tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    train_dl = DataLoader(DS(items, tr_idx, train_tf), batch_size=32, shuffle=True)
    val_dl = DataLoader(DS(items, va_idx, val_tf), batch_size=64)

    model = torchvision.models.mobilenet_v3_small(
        weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state = 0.0, None

    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        sched.step()
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_dl:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(va_idx)
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(model.state_dict())
        print(f"epoch {ep + 1}/{epochs}  val acc {acc:.3f}")

    model.load_state_dict(best_state)
    print("best val acc:", best_acc)
    print("(best epoch was picked on the same validation images -> slightly optimistic)")

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in val_dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            labels += y.tolist()
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))
    print(confusion_matrix(labels, preds))
    return model


def export_onnx(model, out_dir):
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, SIZE, SIZE)
    path = os.path.join(out_dir, "neu_mobilenetv3_small.onnx")
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kwargs)
    except TypeError:  # older PyTorch without the dynamo argument
        torch.onnx.export(model, dummy, path, **kwargs)
    json.dump({"classes": CLASSES, "mean": MEAN, "std": STD, "size": SIZE},
              open(os.path.join(out_dir, "labels.json"), "w"))
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path)
        onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
        torch_out = model(dummy).detach().numpy()
        print("max difference PyTorch vs ONNX:", np.abs(onnx_out - torch_out).max())
    except ImportError:
        print("onnxruntime not installed: skipped the PyTorch-vs-ONNX check")


def calibrate_severity(items, out_dir, threshold=20):
    """Per-class terciles of the anomalous-area ratio over all images."""
    def ratio(path):
        g = cv2.imread(path, 0).astype(np.float32)
        bg = cv2.GaussianBlur(g, (0, 0), 15)
        return float((np.abs(g - bg) > threshold).mean())

    lab = np.array([l for _, l, _ in items])
    r = np.array([ratio(p) for p, _, _ in items])
    cut = {c: [float(np.percentile(r[lab == i], 33)),
               float(np.percentile(r[lab == i], 66))]
           for i, c in enumerate(CLASSES)}
    json.dump({"threshold": threshold, "cutoffs": cut},
              open(os.path.join(out_dir, "severity.json"), "w"), indent=1)
    for c, v in cut.items():
        print(f"{c:16s} low <= {v[0]:.3f} < medium < {v[1]:.3f} <= high")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/content/archive.zip", help="dataset zip")
    ap.add_argument("--data", default="data/neu", help="where to unzip it")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threshold", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if not os.path.isdir(args.data):
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(args.data)

    items = index_images(args.data)
    print("images found:", len(items))
    print(collections.Counter(CLASSES[l] for _, l, _ in items))
    if not items:
        sys.exit("No labelled images found - check the dataset folder layout.")

    groups = [g for _, _, g in items]
    tr_idx, va_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                          .split(np.arange(len(items)), groups=groups))
    print("train:", len(tr_idx), "val:", len(va_idx))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = train(items, tr_idx, va_idx, args.epochs, device)
    export_onnx(model, args.out)
    calibrate_severity(items, args.out, args.threshold)
    print("Done. Copy the 3 files from", args.out, "into models/")


if __name__ == "__main__":
    main()
