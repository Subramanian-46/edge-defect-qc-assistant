# models/

Copy these three files here (produced by `training/train_neu_classifier.py`):

| File | Purpose |
|---|---|
| `neu_mobilenetv3_small.onnx` | defect classifier (about 6 MB) |
| `labels.json` | class names, input size (224), normalisation constants |
| `severity.json` | per-class severity cut-offs (our heuristic) |

The Llama model is NOT stored here (1.14 GB, Meta license). Download
`Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte` and `tokenizer.model` as described
in `../llama_runtime/BUILD_PI4.md`.
