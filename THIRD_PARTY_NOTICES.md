# Third-party notices

Please verify each license text yourself before submission or redistribution.

## Llama 3.2 (Meta)

> Llama 3.2 is licensed under the Llama 3.2 Community License,
> Copyright (c) Meta Platforms, Inc. All Rights Reserved.

Built with Llama. Use of the model is subject to the Llama 3.2 Community License
and Acceptable Use Policy (see the model page on Hugging Face). The model weights
(`.pte`) and `tokenizer.model` are NOT redistributed in this repository; download
them from Hugging Face after accepting the license.

Pre-exported ExecuTorch build used here:
`executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET`
(a pre-exported, 4-bit SpinQuant version of `meta-llama/Llama-3.2-1B-Instruct`;
we did not export or quantize it ourselves).

## ExecuTorch (PyTorch / Meta)

BSD-style license. `llama_runtime/main_serve.cpp` is a modified copy of
`examples/models/llama/main.cpp` from ExecuTorch `release/1.5` and keeps the
original copyright notice. https://github.com/pytorch/executorch

## NEU Surface Defect Database

Hot-rolled steel strip surface defects (1,800 grayscale images, 6 classes:
crazing, inclusion, patches, pitted surface, rolled-in scale, scratches),
Northeastern University (China). The images are NOT redistributed here.
Please cite the original work (verify the reference on the dataset page):
K. Song and Y. Yan, "A noise robust method based on completed local binary
patterns for hot-rolled steel strip surface defects", Applied Surface Science,
2013.
The copy used for training was downloaded from a Kaggle upload
(`rdsunday/neu-urface-defect-database`).

## Libraries

| Component | License (check the project page) |
|---|---|
| PyTorch / torchvision (MobileNetV3-Small, ImageNet weights) | BSD-style |
| ONNX / ONNX Runtime | MIT |
| OpenCV | Apache-2.0 |
| NumPy | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
