# Kaggle cell body: INT4 QAT continuation of the saved BERT-small candidate vs a matched FP32 control.
# Inputs: private dataset simrankalkeri/encoder-catalogue-supervised-private-20261111 and the output of
# notebook simrankalkeri/encoder-capacity-screen-20261201 (Version 2, scriptVersionId 376611337). GPU T4.
import hashlib, importlib.metadata, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime required")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1:
    raise ValueError("Attach the private dataset containing the training archive")
if hashlib.sha256(found[0].read_bytes()).hexdigest() != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Training archive checksum differs")
PARENT_SHA = "4f8ad6afd7f38eb30b6e8d3bc3465c94feadef018b2e86191ac791914cbdab5c"
parent = None
for candidate in Path("/kaggle/input").rglob("model.safetensors"):
    if candidate.parent.name == "bert-small" and hashlib.sha256(candidate.read_bytes()).hexdigest() == PARENT_SHA:
        parent = candidate.parent
        break
if parent is None:
    for archive in Path("/kaggle/input").rglob("encoder_capacity_r2_20261201_outputs.zip"):
        with zipfile.ZipFile(archive) as z:
            target = Path("/kaggle/temp/parent/bert-small")
            target.mkdir(parents=True, exist_ok=True)
            for n in ("model.safetensors", "config.json"):
                (target / n).write_bytes(z.read("bert-small/" + n))
        if hashlib.sha256((target / "model.safetensors").read_bytes()).hexdigest() == PARENT_SHA:
            parent = target
            break
if parent is None:
    raise ValueError("Attach the output of encoder-capacity-screen-20261201 Version 2 (BERT-small parent)")
print("Parent:", parent, flush=True)
project = Path("/kaggle/temp/encoder_int4_qat_20261201")
project.mkdir(exist_ok=False, parents=True)
with zipfile.ZipFile(found[0]) as bundle:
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

env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
working = Path("/kaggle/working/encoder_int4_qat_20261201")
working.mkdir(parents=True, exist_ok=False)
summary = {}
for mode in ("qat", "fp32"):
    out = working / mode
    start = time.time()
    print(f"=== arm {mode}", flush=True)
    completed = subprocess.run([sys.executable, "-u", str(project / "model/train_encoder_int4_qat_20261201.py"),
                                "--parent", str(parent), "--mode", mode, "--epochs", "2",
                                "--encoder-lr", "2e-5", "--head-lr", "2e-4", "--output", str(out)],
                               cwd=project, env=env, timeout=4 * 3600)
    report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    summary[mode] = dict(returncode=completed.returncode, seconds=round(time.time() - start, 1),
                         selected_epoch=report.get("selected_epoch"), status=report.get("status"),
                         final={v: {n: [s["correct"], s["cases"], s["invalid"]] for n, s in d.items()}
                                for v, d in report.get("final", {}).items()})
    (working / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({mode: summary[mode]}), flush=True)
shutil.make_archive("/kaggle/working/encoder_int4_qat_20261201_outputs", "zip", working)
print("INT4 QAT DONE", json.dumps(summary)[:4000], flush=True)
