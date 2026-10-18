# Limitations (be upfront about these in the report)

1. **Six defect types only.** There is no "no defect / unknown" class, and the
   confidence is near 1.00 even when the model is wrong, so it cannot reject
   images it does not know (to be confirmed with the non-NEU test).
2. **One dataset.** Trained on lab-quality NEU steel images; other cameras,
   lighting or metals may perform much worse.
3. **Accuracy figure is optimistic.** NEU images are crops from the same strips and
   the best epoch was chosen on the validation set.
4. **Severity is a heuristic we defined.** NEU has no severity labels. Severity is
   relative to the same defect type; it is not a measured industrial grade.
5. **Advice quality.** A 1B model can be repetitive or generic. The advice is
   grounded on generic notes (not factory data) and is shown as an AI suggestion.
   The action (log / flag / hold) comes from a fixed rule.
6. **Latency.** About 17-26 s per piece of advice on a Pi 4, so advice is for
   operators, not for a per-part line stop. Classification itself is ~25 ms.
7. **Camera/GUI.** The current app takes image files (see README status list).
