# Kaggle cell body: fine-tune the frozen TinyStories student on v10 TRAIN + verified Qwen paraphrases,
# then score plain and schema-constrained decoding. Inputs: private datasets
# encoder-catalogue-supervised-private-20261111 and tinystories-span-kd-private-20261101 (student weights
# inside the capsule parts), and the output of notebook encoder-aug-qat-20261202 (augment-mixed.jsonl). GPU T4.
import hashlib, importlib.metadata, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime required")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1 or sha(found[0]) != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Attach the encoder catalogue private dataset")
manifests = list(Path("/kaggle/input").rglob("student-span-kd-parts.json"))
if len(manifests) != 1:
    raise ValueError("Attach the tinystories-span-kd private dataset")
parts = json.loads(manifests[0].read_text())
Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)
capsule = Path("/kaggle/temp/capsule.zip")
with capsule.open("wb") as out:
    for part in parts["parts"]:
        data = next(manifests[0].parent.rglob(part["name"])).read_bytes()
        if hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError("Part checksum differs: " + part["name"])
        out.write(data)
if sha(capsule) != parts["full_sha256"]:
    raise ValueError("Capsule checksum differs")
student = Path("/kaggle/temp/student_parent")
student.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(capsule) as z:
    for n in z.namelist():
        if n.startswith("assets/student/"):
            (student / n.split("/")[-1]).write_bytes(z.read(n))
if sha(student / "model.safetensors") != "50be47755916e4d92616a74f84dabbcb26445cd7c47577106a25221d7b0e5d0b":
    raise ValueError("Student checksum differs")
AUG_SHA = "480ecee832a325d1c040abeaf337f9be45da30f746d94689874f3b95135853d9"
augment = next((p for p in Path("/kaggle/input").rglob("augment-mixed.jsonl") if sha(p) == AUG_SHA), None)
if augment is None:
    for archive in Path("/kaggle/input").rglob("encoder_aug_qat_20261202_outputs.zip"):
        candidate = Path("/kaggle/temp/augment-mixed.jsonl")
        with zipfile.ZipFile(archive) as z:
            candidate.write_bytes(z.read("augment-mixed.jsonl"))
        if sha(candidate) == AUG_SHA:
            augment = candidate
            break
if augment is None:
    raise ValueError("Attach the output of encoder-aug-qat-20261202 (augment-mixed.jsonl)")
project = Path("/kaggle/temp/student_paraphrase_20261202")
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
for n, p in pins.items():
    try:
        v = importlib.metadata.version(n)
    except importlib.metadata.PackageNotFoundError:
        v = None
    if v != p:
        need.append(f"{n}=={p}")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True, timeout=300)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
working = Path("/kaggle/working/student_paraphrase_20261202")
completed = subprocess.run([sys.executable, "-u", str(project / "model/train_student_paraphrases_20261202.py"),
                            "--student", str(student), "--augment", str(augment),
                            "--fresh", str(project / "evaluation/fresh_test_labelled.jsonl"),
                            "--epochs", "2", "--lr", "1e-4", "--output", str(working)], cwd=project, env=env, timeout=5 * 3600)
print("returncode", completed.returncode, flush=True)
shutil.make_archive("/kaggle/working/student_paraphrase_20261202_outputs", "zip", working)
report = json.loads((working / "report.json").read_text()) if (working / "report.json").exists() else {}
print("STUDENT DONE", json.dumps(dict(selected_epoch=report.get("selected_epoch"), final=report.get("final"))), flush=True)
