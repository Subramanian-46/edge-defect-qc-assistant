# Edge Defect QC Assistant

An **offline** quality-control assistant for steel-surface inspection that runs
entirely on a **Raspberry Pi 4** (Arm Cortex-A72, CPU only, no internet).

Built for the **Arm Bharat AI-SoC Challenge, PS5 – Real-time industrial defect
detection & quality-control assistant** (Manufacturing & Industry 4.0).

> Built with Llama. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the
> Llama 3.2 Community License notice and all other attributions.

## What it does

```
photo of a steel surface
   |
   v
[1] Vision pipeline (ONNX Runtime, CPU)
    MobileNetV3-Small -> defect type (6 classes) -> severity (low / medium / high)
   |
   v
[2] Fixed action rule  (log / flag for manual check / hold part)
   |
   v
[3] Language pipeline (ExecuTorch, CPU)
    Llama 3.2 1B Instruct (4-bit) -> 1-2 sentence advice for the operator,
    grounded in a short reference note per defect type
   |
   v
CSV inspection log
```

The two AI pipelines are **separate** and both run on the Pi's Arm CPU (no Hailo
accelerator is used):

| Pipeline | Model | Runtime |
|---|---|---|
| Vision | MobileNetV3-Small, fine-tuned on NEU (ONNX, 5.9 MB) | ONNX Runtime (CPU) |
| Advisor | Llama 3.2 1B Instruct, SpinQuant 4-bit (`.pte`, 1.14 GB) | **ExecuTorch** (XNNPACK, CPU) |

Safety design: the **action** (log / flag / hold) comes from a fixed rule, never
from the language model. The Llama text is shown as an *AI suggestion based on
generic notes – verify before acting*.

## Measured results (Raspberry Pi 4, 4 GB, 64-bit Raspberry Pi OS)

| Item | Result |
|---|---|
| Classifier accuracy (held-out NEU split, 371 images) | 99.7 % (370/371) – see caveats below |
| Classification time per image on the Pi | ~22-28 ms |
| Llama decode speed | ~4.3 tokens/s |
| Llama start-up (model load + warm-up, once) | ~15 s |
| Advice generation (about 45-60 tokens) | ~17-26 s |

Caveats (details in [docs/limitations.md](docs/limitations.md)): NEU images are
crops from the same steel strips, so the split is only approximately independent;
the model knows only the 6 NEU defect types; severity is a heuristic we defined.

## Repository layout

```
app/             classify.py (vision + severity), app.py (full pipeline + log)
models/          ONNX classifier, labels.json, severity.json  (see models/README.md)
training/        train_neu_classifier.py (Colab/PC: train, export, calibrate)
llama_runtime/   main_serve.cpp (--serve mode), BUILD_PI4.md (cross-compile guide)
scripts/         setup_pi.sh, run_demo.sh
docs/            architecture, results, limitations, report outline
demo/            link to the demonstration video
logs/            inspection_log.csv is written here at run time
```

Not stored in the repo (size / license): the Llama `.pte`, `tokenizer.model`,
the NEU dataset, and the compiled `llama_main` binaries.

## Quick start on the Pi

1. 64-bit Raspberry Pi OS, `dpkg --print-architecture` must say `arm64`.
2. `bash scripts/setup_pi.sh` (installs OpenCV, NumPy and ONNX Runtime in a venv).
3. Build/copy the Llama runner and model: follow
   [llama_runtime/BUILD_PI4.md](llama_runtime/BUILD_PI4.md).
4. Put the three model files in `models/` (see [models/README.md](models/README.md)).
5. Run:

```
source ~/qcenv/bin/activate
python app/app.py --no-llm path/to/image.jpg     # vision only, ~1 s
python app/app.py path/to/image.jpg              # + Llama advice
python app/app.py                                # interactive, Llama stays loaded
```

Paths can be changed with environment variables: `QC_LLAMA_DIR`,
`QC_LLAMA_MODEL`, `QC_LLAMA_TOKENIZER`, `QC_MODELS_DIR`, `QC_LOG`.

## Reproduce the classifier

1. Download the NEU Surface Defect Database (1,800 images, 6 classes; see
   THIRD_PARTY_NOTICES.md for the source and citation).
2. In Google Colab (T4 GPU):
   `pip install -r training/requirements.txt`, then
   `python training/train_neu_classifier.py --zip archive.zip --out outputs`.
3. Copy the three output files into `models/`.

## Challenge requirements

| Requirement | Where |
|---|---|
| Llama model for the advisory component | Llama 3.2 1B Instruct (`app/app.py`) |
| Deployed on-device with ExecuTorch | `llama_runtime/` (cross-compiled runner, `.pte`) |
| Detect defects, classify type and severity | `app/classify.py` |
| Alert operators with actionable recommendations | action rule + Llama advice |
| Log inspection results | `logs/inspection_log.csv` |
| Operate at the edge without cloud | everything runs on the Pi, offline |
| Source code / application / video / report | this repo, `demo/`, `docs/` |

## Status

- [x] Vision pipeline on the Pi
- [x] Llama via ExecuTorch on the Pi, kept resident (`--serve`)
- [x] Inspection log
- [ ] Test with non-NEU images (see docs/results.md)
- [ ] Operator GUI / camera input
- [ ] Demonstration video
- [ ] Technical report

## License

Project code: MIT (see [LICENSE](LICENSE)). Third-party components keep their
own licenses; the Llama model is under the Llama 3.2 Community License.
