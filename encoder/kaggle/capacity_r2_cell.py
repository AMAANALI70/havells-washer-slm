# Kaggle cell body for the 2026-12-01 encoder capacity screen r2 (6 epochs + INT8/INT4 PTQ checks).
# Attach private dataset simrankalkeri/encoder-catalogue-supervised-private-20261111,
# GPU T4, Internet ON. The notebook cell exec()s this file from an embedded payload.
import hashlib, importlib.metadata, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime required")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1:
    raise ValueError("Attach the private dataset containing the training archive")
package = found[0]
if hashlib.sha256(package.read_bytes()).hexdigest() != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Training archive checksum differs")
project = Path("/kaggle/temp/encoder_capacity_r2_20261201")
project.mkdir(exist_ok=False, parents=True)
with zipfile.ZipFile(package) as bundle:
    identities = json.loads(bundle.read("files.json"))
    for name, expected in identities.items():
        if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
            raise ValueError("File checksum differs: " + name)
        bundle.extract(name, project)
for name, (text, expected) in EXTRA_FILES.items():
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
        raise ValueError("Embedded file checksum differs: " + name)
    (project / name).parent.mkdir(parents=True, exist_ok=True)
    (project / name).write_text(text, encoding="utf-8")
pins = {"transformers": "5.17.0", "tokenizers": "0.23.2", "safetensors": "0.8.0"}
need = []
for name, pin in pins.items():
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != pin:
        need.append(f"{name}=={pin}")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True, timeout=300)

from huggingface_hub import hf_hub_download
EPOCHS = 6
ARMS = [
    ("bert-small", "google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90", 1e-4),
    ("bert-mini", "google/bert_uncased_L-4_H-256_A-4", "387825ce42dbb39b87911cdf8e383ee3b25184f8", 2e-4),
]
backbones = {}
for label, repo, revision, _ in ARMS:
    folder = project / "models" / f"capacity-{label}"
    folder.mkdir(parents=True)
    for name in ("config.json", "vocab.txt", "pytorch_model.bin"):
        shutil.copy(hf_hub_download(repo, name, revision=revision), folder / name)
    backbones[label] = folder
print("Backbones downloaded", flush=True)

env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
           TOKENIZERS_PARALLELISM="false")
working = Path("/kaggle/working/encoder_capacity_r2_20261201")
working.mkdir(parents=True, exist_ok=False)
summary = {}
for label, repo, revision, lr in ARMS:
    out = working / label
    start = time.time()
    print(f"=== arm {label} ({repo}@{revision}, encoder lr {lr})", flush=True)
    completed = subprocess.run([sys.executable, "-u", str(project / "model/train_encoder_capacity_r2_20261201.py"),
                                "--backbone", str(backbones[label]), "--backbone-id", repo, "--revision", revision,
                                "--encoder-lr", str(lr), "--epochs", str(EPOCHS), "--output", str(out)],
                               cwd=project, env=env, timeout=4 * 3600)
    report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    quant = json.loads((out / "quantization.json").read_text()) if (out / "quantization.json").exists() else {}
    summary[label] = dict(returncode=completed.returncode, quantization={k: {n: [s["correct"], s["cases"], s["invalid"]] for n, s in v["scores"].items()} for k, v in quant.items()}, seconds=round(time.time() - start, 1),
                          parameters=report.get("parameters"), selected_epoch=report.get("selected_epoch"),
                          status=report.get("status"), validation=report.get("validation"), test=report.get("test"))
    (working / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({label: {k: summary[label][k] for k in ("returncode", "seconds", "parameters", "selected_epoch", "status")}}), flush=True)
for label in summary:
    if (working / label / "recovery.pt").exists():
        (working / label / "recovery.pt").unlink()  # keep the saved output small; selected weights retained
shutil.make_archive("/kaggle/working/encoder_capacity_r2_20261201_outputs", "zip", working)
print("CAPACITY SCREEN DONE", json.dumps(summary, default=str)[:4000], flush=True)
