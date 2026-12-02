"""Modal launcher for the verified Qwen paraphrase job (model/generate_paraphrases_qwen_20261201.py).

Two steps, to keep GPU spend small on a ~$1 credit:
  modal run model/modal_paraphrase_20261201.py::download   # CPU: Qwen3-4B base -> Modal volume
  modal run model/modal_paraphrase_20261201.py              # L4: capped generation + parser check

The project files (frozen v10 bundle contents, generator, prompt module and the
evaluation inputs used only for exclusion) and the step1200 adapter are staged
locally in STAGE and baked into the image. Outputs are written back under
logs/qwen-paraphrase-modal-20261201/.
"""

import json
import os
from pathlib import Path

import modal

STAGE = Path(os.environ.get("HAVELLS_MODAL_STAGE", "modal_stage"))
VOLUME = modal.Volume.from_name("havells-qwen", create_if_missing=True)
BASE_DIR = "/vol/qwen3-4b-instruct-2507-cdbee75f"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
GPU_DEADLINE_SECONDS = 2280   # generator stops starting new batches after 38 min
GPU_TIMEOUT_SECONDS = 2700    # hard Modal kill at 45 min

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0",
                      "peft==0.21.2", "accelerate==1.15.0", "huggingface_hub")
         .add_local_dir(str(STAGE / "project"), "/project")
         .add_local_dir(str(STAGE / "adapter"), "/adapter"))
app = modal.App("havells-qwen-paraphrase-20261201", image=image)


@app.function(volumes={"/vol": VOLUME}, timeout=1800, cpu=2, memory=4096)
def download():
    from huggingface_hub import snapshot_download
    if Path(BASE_DIR, "config.json").exists():
        return "already present"
    snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision=REVISION, local_dir=BASE_DIR,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    VOLUME.commit()
    return sorted(p.name for p in Path(BASE_DIR).iterdir())


@app.function(volumes={"/vol": VOLUME}, gpu="L4", timeout=GPU_TIMEOUT_SECONDS)
def generate(sources: int = 2000, per_source: int = 3, unsafe_batches: int = 12, batch: int = 32):
    import subprocess
    import sys
    out = Path("/tmp/paraphrase_out")
    excludes = ["data/encoder_catalogue_v10_20261111/validation.jsonl", "data/encoder_catalogue_v10_20261111/test.jsonl",
                "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
                "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl",
                "logs/user-test-requests-20261201/requests.txt"]
    cmd = [sys.executable, "-u", "/project/model/generate_paraphrases_qwen_20261201.py", "--base", BASE_DIR,
           "--adapter", "/adapter", "--sources", str(sources), "--per-source", str(per_source),
           "--unsafe-batches", str(unsafe_batches), "--batch", str(batch), "--shard", "0", "--shards", "1",
           "--deadline-seconds", str(GPU_DEADLINE_SECONDS), "--output", str(out)]
    for e in excludes:
        cmd += ["--exclude", "/project/" + e]
    code = subprocess.run(cmd, cwd="/project", env=dict(os.environ, TOKENIZERS_PARALLELISM="false")).returncode
    files = {p.name: p.read_text(encoding="utf-8") for p in out.glob("*")} if out.exists() else {}
    return dict(returncode=code, files=files)


@app.local_entrypoint()
def main(sources: int = 2000, per_source: int = 3):
    result = generate.remote(sources=sources, per_source=per_source)
    target = Path("logs/qwen-paraphrase-modal-20261201")
    target.mkdir(parents=True, exist_ok=True)
    for name, text in result["files"].items():
        (target / name).write_text(text, encoding="utf-8")
    print(json.dumps(dict(returncode=result["returncode"], files=sorted(result["files"]))))
