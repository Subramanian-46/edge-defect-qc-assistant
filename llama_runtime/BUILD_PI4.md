# Building the ExecuTorch Llama runner for Raspberry Pi 4

The Llama advisor runs through **ExecuTorch** on the Pi's Arm CPU. The runner
(`llama_main` + `libllama_runner.so`) is **cross-compiled on a Linux PC** and
copied to the Pi. This is the procedure that worked for this project
(ExecuTorch `release/1.5`, WSL2 Ubuntu on Windows as the build host).

## 0. Requirements

* Pi 4 with a **64-bit** Raspberry Pi OS. Check on the Pi:
  `dpkg --print-architecture` must print `arm64` and `getconf LONG_BIT` must print `64`.
  (`uname -m` alone is not enough: a 64-bit kernel can run a 32-bit userland, and
  then `llama_main` fails with `cannot execute: required file not found`.)
* Build host: Linux or WSL2 Ubuntu, ~8 GB RAM (+ swap), ~20 GB free disk.
* A Hugging Face account that has accepted the Llama 3.2 license.

## 1. Get the model (pre-exported, 4-bit, XNNPACK/CPU)

```
hf auth login
hf download executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET \
  Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte tokenizer.model params.json \
  --local-dir Llama-SpinQuant-ET
scp -r Llama-SpinQuant-ET <user>@<pi-ip>:~/
```

The `.pte` (1.14 GB) and `tokenizer.model` are **not** stored in this repository
(size, and Meta's Llama license terms).

## 2. Build host setup (WSL2 Ubuntu)

Python 3.14 failed (missing headers); **Python 3.12 via `uv` worked**:

```
sudo apt update
sudo apt install -y git cmake build-essential python3-venv python3-pip curl pipx
pipx install uv && pipx ensurepath && exec bash
mkdir ~/executorch-rpi && cd ~/executorch-rpi
git clone -b release/1.5 https://github.com/pytorch/executorch.git
cd executorch
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
pip install "cmake<4"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
```

Tip: put `[wsl2]`, `memory=8GB`, `swap=8GB` into `C:\Users\<you>\.wslconfig`.

## 3. First build with the official Raspberry Pi script

```
./examples/raspberry_pi/setup.sh pi4 2>&1 | tee ~/setup-pi4.log
```

This downloads an aarch64 cross-toolchain and builds everything (30-90 min).
Success ends with `[SUCCESS] LLaMA runner built successfully`.
If git drops a submodule download, run `git submodule update --init --recursive`
and start again.

## 4. Add the `--serve` mode (keeps the model loaded between requests)

```
cp examples/models/llama/main.cpp examples/models/llama/main.cpp.orig
cp <this-repo>/llama_runtime/main_serve.cpp examples/models/llama/main.cpp
cmake --build cmake-out/examples/models/llama --target llama_main -j4
```

Only `main.cpp` is recompiled (a few minutes).

## 5. Deploy to the Pi

```
cd cmake-out/examples/models/llama
ssh <user>@<pi-ip> 'mkdir -p ~/executorch-deployment'
scp llama_main <user>@<pi-ip>:~/executorch-deployment/
scp runner/libllama_runner.so <user>@<pi-ip>:~/executorch-deployment/
```

On the Pi:

```
cd ~/executorch-deployment
chmod +x llama_main
echo 'export LD_LIBRARY_PATH=$(pwd):$LD_LIBRARY_PATH' > setup_env.sh
source setup_env.sh
./llama_main --help
```

## 6. Smoke tests on the Pi

One-shot:

```
./llama_main --model_path ~/Llama-SpinQuant-ET/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte \
  --tokenizer_path ~/Llama-SpinQuant-ET/tokenizer.model \
  --max_new_tokens 32 --temperature 0 --prompt "The capital of France is"
```

Resident mode (prints `<<ET_READY>>`, then accepts prompt-file paths on stdin,
answers with `<<ET_DONE>>`; type `quit` to exit):

```
./llama_main --model_path <pte> --tokenizer_path <tokenizer> \
  --max_new_tokens 60 --temperature 0 --serve
```

The log line `Error parsing json file ... invalid literal` printed at start-up is
harmless (the tokenizer tries one format, then falls back).

## Measured on the Pi 4 (4 GB)

| Item | Value |
|---|---|
| Model file | 1.14 GB (Llama 3.2 1B Instruct, SpinQuant 4-bit weights) |
| Decode speed | ~4.3 tokens/s |
| Prefill speed | ~14.5 tokens/s (56-token prompt) |
| Model load | ~12 s (once, in `--serve` mode) |
| Forcing `--cpu_threads 4` | no change (the runner already used all cores) |
