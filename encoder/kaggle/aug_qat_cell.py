# Kaggle cell body: INT4 QAT continuation of the QAT candidate on v10 TRAIN + verified Qwen paraphrases.
# Inputs: private dataset encoder-catalogue-supervised-private-20261111, output of notebook
# encoder-int4-qat-20261201 (QAT parent), output of notebook qwen-paraphrase-data-20261201 (Version 3). GPU T4.
import hashlib, importlib.metadata, json, os, random, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime required")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1 or sha(found[0]) != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Attach the encoder catalogue private dataset")
PARENT_SHA = "3c6fbad5267408d546ee09422b93c4e3feadbf9715aeed8d8668e0adda64e643"
parent = next((p.parent for p in Path("/kaggle/input").rglob("model.safetensors") if p.parent.name == "qat" and sha(p) == PARENT_SHA), None)
if parent is None:
    for archive in Path("/kaggle/input").rglob("encoder_int4_qat_20261201_outputs.zip"):
        target = Path("/kaggle/temp/parent/qat")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for n in ("model.safetensors", "config.json"):
                (target / n).write_bytes(z.read("qat/" + n))
        if sha(target / "model.safetensors") == PARENT_SHA:
            parent = target
            break
if parent is None:
    raise ValueError("Attach the output of encoder-int4-qat-20261201 (QAT parent)")
AUG_SHA = "5e870fa0c307aec23b05fe52eac21a9d4e7ceb5535a8bd149e5ccf0bd519dc94"
aug = next((p for p in Path("/kaggle/input").rglob("paraphrases.jsonl") if sha(p) == AUG_SHA), None)
if aug is None:
    for archive in Path("/kaggle/input").rglob("paraphrase_qwen_20261201_outputs.zip"):
        with zipfile.ZipFile(archive) as z:
            candidate = Path("/kaggle/temp/paraphrases.jsonl")
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(z.read("paraphrases.jsonl"))
        if sha(candidate) == AUG_SHA:
            aug = candidate
            break
if aug is None:
    raise ValueError("Attach the output of qwen-paraphrase-data-20261201 Version 3")
print("Parent:", parent, "Augment:", aug, flush=True)

# Keep every verified paraphrase; cap the repetitive unsafe refusals at 400 distinct requests.
rows = [json.loads(l) for l in aug.read_text(encoding="utf-8").splitlines() if l.strip()]
para = [r for r in rows if r["category"] == "paraphrase"]
unsafe, seen = [], set()
for r in rows:
    if r["category"] != "unsafe":
        continue
    key = re.sub(r"[^a-z]+", " ", r["input"].lower()).strip()
    if key not in seen:
        seen.add(key)
        unsafe.append(r)
random.Random(20261202).shuffle(unsafe)
mixed = para + unsafe[:400]
augment = Path("/kaggle/temp/augment-mixed.jsonl")
augment.parent.mkdir(parents=True, exist_ok=True)
augment.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed), encoding="utf-8")
print("Augment rows:", dict(paraphrase=len(para), unsafe_distinct=len(unsafe), unsafe_used=min(400, len(unsafe))), flush=True)

project = Path("/kaggle/temp/encoder_aug_qat_20261202")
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
working = Path("/kaggle/working/encoder_aug_qat_20261202")
working.mkdir(parents=True, exist_ok=False)
out = working / "aug_qat"
cmd = [sys.executable, "-u", str(project / "model/train_encoder_int4_qat_aug_20261201.py"), "--parent", str(parent),
       "--parent-sha", PARENT_SHA, "--augment", str(augment), "--augment-sha", sha(augment), "--mode", "qat", "--epochs", "2",
       "--encoder-lr", "2e-5", "--head-lr", "2e-4", "--output", str(out),
       "--extra-eval", "user30_clear=" + str(project / "logs/user-test-requests-20261201/draft-gold-clear.jsonl"),
       "--extra-eval", "user30_all=" + str(project / "logs/user-test-requests-20261201/draft-gold.jsonl")]
start = time.time()
completed = subprocess.run(cmd, cwd=project, env=env, timeout=4 * 3600)
shutil.copy(augment, working / "augment-mixed.jsonl")
report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
summary = dict(returncode=completed.returncode, seconds=round(time.time() - start, 1), selected_epoch=report.get("selected_epoch"),
               final={v: {n: [s["correct"], s["cases"], s["invalid"]] for n, s in d.items()} for v, d in report.get("final", {}).items()})
(working / "summary.json").write_text(json.dumps(summary, indent=2))
shutil.make_archive("/kaggle/working/encoder_aug_qat_20261202_outputs", "zip", working)
print("AUG QAT DONE", json.dumps(summary)[:4000], flush=True)
