# Results

## Classifier (NEU, 1,800 images, 6 classes)

* Split: grouped, 1,429 train / 371 validation (neighbouring image numbers kept together).
* Validation accuracy: 99.7 % (370/371); the one error was a scratch predicted as inclusion.
* Pi check: 18 held-out images classified correctly on the Pi 4 (same as Colab).
* Caveat: the best epoch was chosen on the same validation images and NEU crops
  come from the same strips, so treat this as "about 99 % on a held-out NEU split".

## Speed on the Raspberry Pi 4 (4 GB)

| Step | Time |
|---|---|
| Classification of one image | ~22-28 ms |
| Llama start-up (load + warm-up), once | ~15 s |
| Advice, one-shot `llama_main` (load every time) | ~32-36 s |
| Advice, resident `--serve` mode | ~17-26 s |
| Llama decode / prefill | ~4.3 / ~14.5 tokens/s |
| Using `--cpu_threads 4` | no change |

## Non-NEU images (unknown things)  --  TODO

Photos of clean metal, rusty metal, a PCB, a wall, fabric, a NEU image on a screen.
Record the predicted label and confidence for each, e.g.:

| Photo | Predicted | Confidence | Comment |
|---|---|---|---|
| ... | ... | ... | ... |

Expectation to verify: the model has no "none of these" class, so it will probably
label non-defect images as one of the six defects with high confidence.
