# Technical report outline

1. Problem and goal (PS5), why offline edge inference
2. System overview and architecture diagram (docs/architecture.md)
3. Hardware and software (Pi 4 4 GB, 64-bit OS, versions)
4. Vision pipeline: dataset, split, model, training, export, accuracy (+ caveats)
5. Severity rule: definition and why it is relative (+ calibration table from severity.json)
6. Llama pipeline: model choice, 4-bit quantisation, ExecuTorch cross-compile,
   --serve mode, prompt design and grounding
7. Integration and operator output (action rule, CSV log)
8. Measured performance (docs/results.md)
9. Tests with unknown / non-NEU images and what they showed
10. Limitations and future work (camera, "no defect" class, GUI, Hailo option)
11. Challenge requirements checklist
12. Attributions and licenses (THIRD_PARTY_NOTICES.md)
