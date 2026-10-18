# Architecture

Everything runs on one Raspberry Pi 4 (4 GB, 64-bit OS, CPU only), offline.

```
                +-----------------------------------------------+
 image  ------> |  app/classify.py   (ONNX Runtime, CPU)        |
 (file/camera)  |   resize 224, normalise -> MobileNetV3-Small  |
                |   -> defect type + confidence                 |
                |   -> anomalous-area ratio -> severity         |
                +----------------------+------------------------+
                                       |  defect, severity
                                       v
                +-----------------------------------------------+
                |  app/app.py                                   |
                |   fixed rule: severity -> action              |
                |   prompt = system text + defect + severity    |
                |            + reference note for that defect   |
                +----------------------+------------------------+
                                       |  prompt file path (stdin pipe)
                                       v
                +-----------------------------------------------+
                |  llama_main --serve    (ExecuTorch, CPU)      |
                |   Llama 3.2 1B Instruct, 4-bit (.pte)         |
                |   model stays loaded between requests         |
                +----------------------+------------------------+
                                       |  advice text
                                       v
                       screen output  +  logs/inspection_log.csv
```

## Pipeline 1: vision (documented separately, as the challenge asks)

* Model: torchvision MobileNetV3-Small, ImageNet weights, new 6-way head,
  trained in Colab on the NEU database, exported to ONNX (5.9 MB).
* Runtime: ONNX Runtime on the Cortex-A72 CPU, about 22-28 ms per image.
* No Hailo/NPU is used.

## Pipeline 2: language advisor

* Model: Llama 3.2 1B Instruct, pre-exported 4-bit SpinQuant `.pte` (1.14 GB).
* Runtime: ExecuTorch runner (`llama_main`), XNNPACK backend, cross-compiled
  for aarch64. `--serve` mode (our change) keeps the model loaded and answers
  one prompt file per request (`<<ET_READY>>`, `<<ET_DONE>>` markers).
* Speed: ~4.3 tokens/s decode, ~14.5 tokens/s prefill, ~12 s one-time load.

## Severity rule (our own heuristic; NEU has no severity labels)

1. `diff = |gray - GaussianBlur(gray, sigma 15)|`
2. `area = share of pixels with diff > 20`
3. Compare `area` with the 33rd and 66th percentile of the same defect class
   over the 1,800 NEU images -> low / medium / high.

So "high" means "large for this type of defect", not an industrial standard.

## Grounding of the advice

A 1B model invents facts when left alone, so each prompt contains a short
reference note for the detected defect. The notes are generic hot-rolled-steel
knowledge, not factory data, and must be reviewed by a process engineer.
