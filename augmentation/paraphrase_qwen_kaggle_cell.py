# Kaggle cell body: verified Qwen paraphrases of v10 TRAIN requests (two shards, one per T4).
# Inputs: private datasets simrankalkeri/encoder-catalogue-supervised-private-20261111 and
# simrankalkeri/tinystories-span-kd-private-20261101 (Qwen washer adapter inside the capsule parts).
# GPU T4 x2, Internet ON (pinned Qwen3-4B-Instruct-2507 base download).
import hashlib, importlib.metadata, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import torch

if torch.cuda.device_count() < 1:
    raise RuntimeError("GPU runtime required")
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1 or hashlib.sha256(found[0].read_bytes()).hexdigest() != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Attach the encoder catalogue private dataset (bundle checksum)")
manifests = list(Path("/kaggle/input").rglob("student-span-kd-parts.json"))
if len(manifests) != 1:
    raise ValueError("Attach the tinystories-span-kd private dataset (Qwen adapter parts)")
parts = json.loads(manifests[0].read_text())
capsule = Path("/kaggle/temp/capsule.zip")
capsule.parent.mkdir(parents=True, exist_ok=True)
with capsule.open("wb") as out:
    for part in parts["parts"]:
        data = next(manifests[0].parent.rglob(part["name"])).read_bytes()
        if hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError("Part checksum differs: " + part["name"])
        out.write(data)
if hashlib.sha256(capsule.read_bytes()).hexdigest() != parts["full_sha256"]:
    raise ValueError("Capsule checksum differs")
adapter = Path("/kaggle/temp/qwen-adapter")
adapter.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(capsule) as z:
    for n in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / n).write_bytes(z.read("assets/teacher-adapter/" + n))
if hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() != "617216215ceae6206243d0b3e41761513765758ec5cb96a94489ee9d6e4c0f94":
    raise ValueError("Qwen adapter checksum differs")
project = Path("/kaggle/temp/paraphrase_20261201")
project.mkdir(exist_ok=False, parents=True)
with zipfile.ZipFile(found[0]) as bundle:
    for name, expected in json.loads(bundle.read("files.json")).items():
        if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
            raise ValueError("File checksum differs: " + name)
        bundle.extract(name, project)
for name, (text, expected) in EXTRA_FILES.items():
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
        raise ValueError("Embedded file checksum differs: " + name)
    (project / name).parent.mkdir(parents=True, exist_ok=True)
    (project / name).write_text(text, encoding="utf-8")
pins = {"transformers": "5.17.0", "tokenizers": "0.23.2", "safetensors": "0.8.0", "peft": "0.21.2", "accelerate": "1.15.0"}
need = []
for name, pin in pins.items():
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != pin:
        need.append(f"{name}=={pin}")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True, timeout=600)
# The image's torchao 0.10 is rejected by peft/transformers imports; it is not used here.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False, timeout=300)
from huggingface_hub import snapshot_download
base = snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554",
                         local_dir="/kaggle/temp/qwen3-4b", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
print("Base downloaded", flush=True)
out = Path("/kaggle/working/paraphrase_qwen_20261201")
out.mkdir(parents=True, exist_ok=False)
excludes = ["data/encoder_catalogue_v10_20261111/validation.jsonl", "data/encoder_catalogue_v10_20261111/test.jsonl",
            "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl",
            "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl", "logs/user-test-requests-20261201/requests.txt"]
shards = min(2, torch.cuda.device_count())
procs = []
for shard in range(shards):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-u", str(project / "model/generate_paraphrases_qwen_20261201.py"), "--base", base,
           "--adapter", str(adapter), "--sources", "3000", "--per-source", "4", "--shard", str(shard), "--shards", str(shards),
           "--deadline-seconds", str(3 * 3600), "--output", str(out)]
    for e in excludes:
        cmd += ["--exclude", str(project / e)]
    procs.append(subprocess.Popen(cmd, cwd=project, env=env))
codes = [p.wait() for p in procs]
print("Shard exit codes:", codes, flush=True)
merged = out / "paraphrases.jsonl"
with merged.open("w", encoding="utf-8") as m:
    for shard in range(shards):
        p = out / f"paraphrases-shard{shard}.jsonl"
        if p.exists():
            m.write(p.read_text(encoding="utf-8"))
rows = [json.loads(l) for l in merged.read_text(encoding="utf-8").splitlines() if l.strip()]
print("PARAPHRASE DONE", json.dumps(dict(kept=len(rows), categories={c: sum(r["category"] == c for r in rows) for c in ("paraphrase", "unsafe")},
                                          sha256=hashlib.sha256(merged.read_bytes()).hexdigest())), flush=True)
shutil.make_archive("/kaggle/working/paraphrase_qwen_20261201_outputs", "zip", out)
