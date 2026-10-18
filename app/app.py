"""Offline defect-QC assistant for Raspberry Pi 4.

image -> defect type + severity (ONNX Runtime) -> fixed action rule
      -> short advice from Llama 3.2 1B (ExecuTorch, kept loaded via --serve)
      -> CSV inspection log

Usage:
    python app/app.py image1.jpg image2.jpg      # inspect given images
    python app/app.py                            # interactive: type image paths
    python app/app.py --no-llm image.jpg         # vision only (fast)
"""
import os, sys, csv, time, subprocess, tempfile, datetime
import cv2
from classify import analyze

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_DIR = os.environ.get("QC_LLAMA_DIR", os.path.join(HOME, "executorch-deployment"))
LLAMA_BIN = os.path.join(LLAMA_DIR, "llama_main")
MODEL = os.environ.get("QC_LLAMA_MODEL", os.path.join(
    HOME, "Llama-SpinQuant-ET", "Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte"))
TOKENIZER = os.environ.get("QC_LLAMA_TOKENIZER", os.path.join(
    HOME, "Llama-SpinQuant-ET", "tokenizer.model"))
LOG = os.environ.get("QC_LOG", os.path.join(HERE, "..", "logs", "inspection_log.csv"))

# Generic reference notes (NOT factory data). Have a process engineer review them.
NOTES = {
    "crazing": "Fine network of surface cracks, often linked to thermal stress or uneven cooling. Check cooling and reheating conditions and the depth of the cracks.",
    "inclusion": "Foreign non-metallic particles at or near the surface, usually from steelmaking or casting. Check casting records and send a sample for lab analysis.",
    "patches": "Rough irregular areas, often from scale that was not fully removed. Check descaling water pressure and nozzles, and inspect the rolls.",
    "pitted_surface": "Small pits, often from scale pressed in and then removed, or worn rolls. Check descaling and the roll surface condition.",
    "rolled-in_scale": "Oxide scale pressed into the surface during rolling. Check descaler nozzles and pressure before the rolling stands.",
    "scratches": "Linear marks, usually from contact with guides, rolls or handling equipment. Check guides and rollers for burrs or debris.",
}
# The decision comes from a fixed rule, never from the language model.
ACTIONS = {
    "low": "Log the result and continue; keep monitoring.",
    "medium": "Flag the part for a manual check.",
    "high": "Hold the part for inspection before it goes on.",
}

HDR = "<|start_header_id|>{}<|end_header_id|>\n\n"


def chat_prompt(system, user):
    return ("<|begin_of_text|>" + HDR.format("system") + system + "<|eot_id|>"
            + HDR.format("user") + user + "<|eot_id|>" + HDR.format("assistant"))


WARMUP_PROMPT = chat_prompt("You are a helpful assistant.",
                            "Reply with the single word OK.")


def build_prompt(res):
    name = res["defect"].replace("_", " ")
    system = ("You are a quality control assistant for a steel factory. "
              "Use only the reference notes given. Reply in at most 2 short "
              "sentences: the likely cause, then what the operator should check.")
    user = (f"Defect: {name}. Severity: {res['severity']}.\n"
            f"Reference notes: {NOTES[res['defect']]}\n"
            "Give advice for the operator.")
    return chat_prompt(system, user)


def extract_answer(out):
    marker = "assistant<|end_header_id|>"
    i = out.rfind(marker)
    text = out[i + len(marker):] if i >= 0 else out
    for stop in ("<|eot_id|>", "PyTorchObserver"):
        j = text.find(stop)
        if j >= 0:
            text = text[:j]
    text = text.strip()
    if text and text[-1] not in ".!?" and "." in text:
        text = text[:text.rfind(".") + 1]
    return text


class LlamaServer:
    """Starts llama_main once in --serve mode and keeps the model loaded."""

    def __init__(self):
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = LLAMA_DIR + ":" + env.get("LD_LIBRARY_PATH", "")
        cmd = [LLAMA_BIN, "--model_path", MODEL, "--tokenizer_path", TOKENIZER,
               "--max_new_tokens", "60", "--temperature", "0", "--serve"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1, env=env)
        self._read_until(("<<ET_READY>>",))

    def _read_until(self, markers):
        buf = []
        while True:
            line = self.p.stdout.readline()
            if line == "":
                raise RuntimeError("The Llama process ended unexpectedly")
            for m in markers:
                if m in line:
                    return "".join(buf), m
            buf.append(line)

    def ask(self, prompt):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(prompt)
            path = f.name
        t = time.time()
        self.p.stdin.write(path + "\n")
        self.p.stdin.flush()
        out, marker = self._read_until(("<<ET_DONE>>", "<<ET_ERROR>>"))
        os.unlink(path)
        secs = time.time() - t
        if marker == "<<ET_ERROR>>":
            return "(Llama reported an error)", secs
        return extract_answer(out), secs

    def close(self):
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def log_row(row):
    os.makedirs(os.path.dirname(os.path.abspath(LOG)), exist_ok=True)
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "image", "defect", "confidence", "area",
                        "severity", "action", "advice", "llm_seconds"])
        w.writerow(row)


def inspect(path, llama):
    img = cv2.imread(path)
    if img is None:
        print(path, "could not be read")
        return
    res = analyze(img)
    action = ACTIONS[res["severity"]]
    kind = res["defect"].replace("_", " ")
    print(f"\nImage:    {os.path.basename(path)}")
    print(f"Defect:   {res['defect']} (confidence {res['confidence']:.2f})")
    print(f"Severity: {res['severity']} ({res['area']*100:.1f}% of surface flagged; "
          f"relative to typical {kind} cases)")
    print(f"Action:   {action}")
    advice, secs = "", 0.0
    if llama is not None:
        print("Generating advice with Llama, please wait...")
        advice, secs = llama.ask(build_prompt(res))
        print(f"AI advice ({secs:.0f} s): {advice}")
        print("(AI suggestion from generic notes - verify before acting)")
    log_row([datetime.datetime.now().isoformat(timespec="seconds"),
             os.path.basename(path), res["defect"],
             f"{res['confidence']:.3f}", f"{res['area']:.4f}",
             res["severity"], action, advice, f"{secs:.1f}"])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_llm = "--no-llm" not in sys.argv
    llama = None
    try:
        if use_llm:
            print("Starting Llama (about 15 s, only once)...")
            t = time.time()
            llama = LlamaServer()
            llama.ask(WARMUP_PROMPT)
            print(f"Llama ready in {time.time() - t:.0f} s.")
        if args:
            for p in args:
                inspect(os.path.expanduser(p), llama)
        else:
            while True:
                p = input("\nImage path (q to quit): ").strip().strip('"').strip("'")
                if p.lower() in ("q", "quit"):
                    break
                if p:
                    inspect(os.path.expanduser(p), llama)
    finally:
        if llama is not None:
            llama.close()


if __name__ == "__main__":
    main()
