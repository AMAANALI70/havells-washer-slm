# Kaggle cell body: student round 3 — continue the paraphrase-fine-tuned TinyStories student on
# v10 TRAIN + verified Qwen paraphrases + the teammate's V10.5 template augmentation (regenerated here with
# his generator, --v5, fixed seed), then score plain and schema-constrained decoding.
# Inputs: private dataset encoder-catalogue-supervised-private-20261111, output of notebook
# student-paraphrase-finetune-20261202 (round-2 student), output of notebook encoder-aug-qat-20261202
# (augment-mixed.jsonl). GPU T4.
import hashlib, importlib.metadata, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU runtime required")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)
found = list(Path("/kaggle/input").rglob("encoder_catalogue_supervised_20261111.bundle"))
if len(found) != 1 or sha(found[0]) != "29f38859d68eb37bbba8fea01a0ab72d85b56af1908999eaeb051af5fe4499dd":
    raise ValueError("Attach the encoder catalogue private dataset")
PARENT_SHA = "a42283630684a0b7369e5fe141f24477afaa3aac5cb925551a8c8bb32e3e1bf9"
student = next((p.parent for p in Path("/kaggle/input").rglob("model.safetensors") if sha(p) == PARENT_SHA), None)
if student is None:
    for archive in Path("/kaggle/input").rglob("student_paraphrase_20261202_outputs.zip"):
        target = Path("/kaggle/temp/student_round2")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if n.startswith("model/") and not n.endswith("/"):
                    (target / n[6:]).write_bytes(z.read(n))
        if sha(target / "model.safetensors") == PARENT_SHA:
            student = target
            break
if student is None:
    raise ValueError("Attach the output of student-paraphrase-finetune-20261202 (round-2 student)")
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
print("Student:", student, "Augment:", augment, flush=True)

project = Path("/kaggle/temp/student_round3_20261202")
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
    (project / name).write_text(text, encoding="utf-8", newline="")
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

# v10 root for the teammate's generator: schema/ (contract modules + field guide), test split, holdout, challenge.
root = Path("/kaggle/temp/v10root")
(root / "schema").mkdir(parents=True)
(root / "encoder_catalogue_v10_20261111").mkdir()
(root / "extra_eval").mkdir()
for n in ("command_contract.py", "command_contract_v7.py", "command_contract_v8.py", "command_contract_v10.py"):
    shutil.copy(project / "data" / n, root / "schema" / n)
shutil.copy(project / "schema/command-schema-v10-field-guide-20261023.md", root / "schema/command-schema-v10-field-guide-20261023.md")
shutil.copy(project / "data/encoder_catalogue_v10_20261111/test.jsonl", root / "encoder_catalogue_v10_20261111/test.jsonl")
shutil.copy(project / "data/encoder_catalogue_v10_corrections_20261111/holdout.jsonl", root / "extra_eval/holdout.jsonl")
shutil.copy(project / "data/encoder_catalogue_v10_intent_contrasts_20261113/challenge.jsonl", root / "extra_eval/challenge.jsonl")
teammate_aug = Path("/kaggle/temp/augmentation_v10_5.jsonl")
gen = subprocess.run([sys.executable, str(project / "approach2/experiment_v10_2_realworld/build_augmentation_v10_2.py"),
                      str(root), str(teammate_aug), "--v5"], capture_output=True, text=True, timeout=1800)
print(gen.stdout[-600:], gen.stderr[-1500:], flush=True)
if gen.returncode != 0:
    raise RuntimeError("Teammate augmentation generator failed")
TEAMMATE_SHA = "11c525011052f24a5f7f822575a334e667ff86cc0c9b738c4795112d786a20ff"
got = sha(teammate_aug)
print("Teammate augmentation sha256", got, "matches local:" , got == TEAMMATE_SHA, flush=True)

env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
working = Path("/kaggle/working/student_round3_20261202")
completed = subprocess.run([sys.executable, "-u", str(project / "model/train_student_paraphrases_20261202.py"),
                            "--student", str(student), "--augment", str(augment), "--extra-train", str(teammate_aug),
                            "--fresh", str(project / "evaluation/fresh_test_labelled.jsonl"),
                            "--epochs", "2", "--lr", "5e-5", "--output", str(working)], cwd=project, env=env, timeout=5 * 3600)
print("returncode", completed.returncode, flush=True)
(working / "teammate_augmentation_sha256.txt").write_text(got + "\n")
shutil.make_archive("/kaggle/working/student_round3_20261202_outputs", "zip", working)
report = json.loads((working / "report.json").read_text()) if (working / "report.json").exists() else {}
print("STUDENT ROUND3 DONE", json.dumps(dict(selected_epoch=report.get("selected_epoch"), final=report.get("final"))), flush=True)
