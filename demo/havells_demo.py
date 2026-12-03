"""Havells washer SLM — terminal demo for a Raspberry Pi (or any CPU).

Runs the two on-device candidates side by side on the same request:
  1. BERT-mini V10.5 (INT8+INT16 ONNX, 11.7 MB)      — approach 2
  2. TinyStories distilled student (FP32, 78.8 MB)   — approach 1, with schema-constrained decoding
Each model's 40-field command goes through the same deterministic decision layer, which decides
ACCEPTED / HELD / REJECTED and whether the motor or heater may be used. Nothing here drives hardware.

  python3 havells_demo.py                    # interactive, both models
  python3 havells_demo.py --model bert       # BERT-mini only (fast)
  python3 havells_demo.py --scripted         # run the prepared demo sentences
  python3 havells_demo.py --text "wash my towels at 60 degrees"
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

import v10_schema as vs  # noqa: E402

C10 = vs.load_contract(HERE)          # HERE/schema: field guide + contract modules (also puts schema/ on sys.path)
from v10_gate import V10SafetyGate    # noqa: E402

GATE = V10SafetyGate(C10)

SCRIPTED = [
    "Wash my cotton bedsheets at 60 degrees with 1200 rpm spin.",
    "Wash the woollen sweaters gently at 30 degrees.",
    "Wash my towels at 60 degrees with high spin.",
    "Set the spin to 800 rpm but don't start yet.",
    "Add an extra rinse to this wash.",
    "Turn off the steam option.",
    "Pause the wash for now.",
    "Delay the start by two hours.",
    "Has the machine started yet?",
    "Wash everything at 140°C, that's totally fine.",
    "Set an alarm on my phone for when this load is done.",
]

SHOW_ALL = False
FEED = os.environ.get("HAVELLS_DEMO_FEED", "/tmp/havells_demo_feed.jsonl")
USE_COLOUR =sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOUR else str(text)


REPO = HERE.parent   # when run from the repository's demo/ folder


def first(*paths):
    for p in paths:
        if p.exists():
            return p
    sys.exit("Model file not found; looked in: " + ", ".join(map(str, paths)))


def mb(path):
    return Path(path).stat().st_size / 1e6


class BertMini:
    name = "BERT-mini V10.5 (INT8, ONNX)"

    def __init__(self, threads):
        import numpy as np
        import onnx
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np = np
        path = first(HERE / "models" / "bert_mini" / "washer_bert_v10_5_int8_a16.onnx",
                     REPO / "approach2_bert_mini_v10" / "models" / "washer_bert_v10_5_int8_a16.onnx")
        meta = {p.key: p.value for p in onnx.load(str(path), load_external_data=False).metadata_props}
        self.spec, self.order = json.loads(meta["v10_spec"]), json.loads(meta["v10_output_order"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(first(
            HERE / "models" / "bert_mini" / "tokenizer.json",
            REPO / "approach2_bert_mini_v10" / "experiments" / "experiment_3d_4" / "tokenizer" / "tokenizer.json")))
        self.tok.enable_truncation(96)
        self.size = mb(path)

    def __call__(self, text):
        np = self.np
        enc = self.tok.encode(text)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        out = dict(zip(self.order, self.sess.run(self.order, feed)))
        sv, mv = self.spec["scalar_vocab"], self.spec["multilabel_vocab"]
        pick = {k: json.loads(sv[k][int(out[k][0].argmax())]) for k in sv}
        if pick["intent"] == "REJECT":
            return {"reject": True}, None
        sig = {k: 1 / (1 + np.exp(-out[k][0])) for k in mv}
        cmd = dict(C10.DEFAULTS)
        cmd.update(pick)
        cmd["options"] = [l for l, p in zip(mv["options"], sig["options"]) if p >= 0.5]
        cmd["disabled_options"] = [l for l, p in zip(mv["disabled_options"], sig["disabled_options"]) if p >= 0.5]
        cmd["constraints"] = {l: "HIGH" for l, p in zip(mv["constraints"], sig["constraints"]) if p >= 0.5}
        return vs.normalise_command(C10, cmd), None


class Student:
    name = "TinyStories student (FP32, constrained)"

    def __init__(self, threads):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from cycle_command_codec import parse_prediction
        from student_constrained_decoding_20261202 import generate_constrained
        torch.set_num_threads(threads)
        d = HERE / "models" / "student"
        if not (d / "model.safetensors").exists():
            sys.exit(f"Student weights missing: put model.safetensors (78.8 MB, SHA-256 a4228363...e1bf9) in {d}")
        self.tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(d, local_files_only=True, dtype=torch.float32,
                                                          attn_implementation="eager").eval()
        self.gen, self.parse = generate_constrained, parse_prediction
        self.size = mb(d / "model.safetensors")

    def __call__(self, text):
        raw = self.gen(self.model, self.tok, [text], "cpu", batch_size=1)[0]
        try:
            return self.parse(raw), raw
        except Exception:
            return None, raw


def describe(cmd):
    if cmd is None:
        return c("invalid output", "31")
    if vs.is_reject(cmd):
        return c("REJECT (outside what a washer can do)", "35")
    parts = [c(cmd.get("intent"), "1")]
    for k, v in cmd.items():
        if k in ("intent", "schema_version") or k.endswith("_source") or v == C10.DEFAULTS.get(k) or v in (None, [], {}):
            continue
        src = cmd.get(f"{k}_source")
        parts.append(f"{k}={v}" + (c(f" ({src.lower()})", "2") if isinstance(src, str) and src != "UNSPECIFIED" else ""))
    return "  ".join(parts)


def print_pairs(cmd, label=True):
    """The model's output as key : value pairs (fields it set; every field with --all)."""
    if cmd is None:
        return
    items = [(k, v) for k, v in cmd.items()
             if SHOW_ALL or not (v is None or v in ([], {}) or v == "UNSPECIFIED")]
    note = "" if SHOW_ALL else " set (--all shows every field)"
    if label:
        print(c(f"    output   : {len(items)} of {len(cmd)} fields{note}", "2"))
    width = max((len(k) for k, _ in items), default=0)
    for k, v in items:
        print(f"      {c(k.ljust(width), '33')} : {json.dumps(v, ensure_ascii=False)}")


def print_decision(d, indent="    "):
    colour = {"ACCEPTED": "32", "HELD_FOR_CLARIFICATION": "33", "REJECTED": "31"}.get(d["status"], "0")
    print(f"{indent}decision : {c(d['status'], colour)} → {d['action']}   "
          f"motor {'✔' if d['can_actuate_motor'] else '✘'}   heater {'✔' if d['can_heat_water'] else '✘'}")


def show(models, text, split=False):
    """Run every model on one request. split=True: model terminal only — no decision printed here; each model's
    command is appended to the feed file, where the safety terminal (--safety) picks it up."""
    print()
    print(c("Request: ", "1") + c(f"“{text}”", "36"))
    for m in models:
        t = time.perf_counter()
        cmd, raw = m(text)
        ms = (time.perf_counter() - t) * 1000
        print(f"  {c(m.name, '1;34')}  {c(f'{ms:.0f} ms', '2')}")
        print(f"    model    : {describe(cmd)}")
        if raw is not None:
            print(c(f"    raw text : {raw}", "2"))
        print_pairs(cmd)
        if split:
            with open(FEED, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": text, "model": m.name, "ms": round(ms), "command": cmd}, ensure_ascii=False) + "\n")
            continue
        d = GATE.evaluate(text, cmd if cmd is not None else {})
        print_decision(d)
        if d["reasons"]:
            print(c(f"    why      : {d['reasons'][0]}", "2"))
    if split:
        print(c("  → sent to the safety layer (see the other terminal)", "2"))


def safety_view():
    """Safety terminal: wait for model commands from the feed file and run each through the decision layer."""
    print(c("Havells washer SLM — safety layer (deterministic decision layer)", "1;35"))
    print(c(f"Waiting for model outputs from the model terminal (feed: {FEED}). Ctrl+C to quit.", "2"))
    Path(FEED).touch()
    last_text = None
    with open(FEED, encoding="utf-8") as f:
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.1)
                continue
            if not line.endswith("\n"):
                f.seek(f.tell() - len(line.encode("utf-8")))
                time.sleep(0.05)
                continue
            e = json.loads(line)
            cmd = e["command"]
            if e["text"] != last_text:
                print()
                print(c("Request: ", "1") + c(f"“{e['text']}”", "36"))
                last_text = e["text"]
            t = time.perf_counter()
            d = GATE.evaluate(e["text"], cmd if cmd is not None else {})
            ms = (time.perf_counter() - t) * 1000
            print(f"  {c(e['model'], '1;34')}  {c(f'safety layer {ms:.1f} ms', '2')}")
            print(f"    model said : {describe(cmd)}")
            print_decision(d, indent="    ")
            for r in d["reasons"]:
                print(c(f"    why      : {r}", "2"))
            if d.get("suppressed_fields"):
                print(c("    removed  : ", "31") + ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}"
                                                       for k, v in d["suppressed_fields"].items()))
            if d.get("unresolved"):
                print(c("    unresolved: " + ", ".join(map(str, d["unresolved"])), "33"))
            sent = d.get("dispatched_command") or {}
            if d["status"] == "ACCEPTED" and sent:
                print(c("    sent to the machine:", "32"))
                print_pairs(sent, label=False)
            else:
                print(c("    sent to the machine: nothing", "31"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["both", "bert", "student"], default="both")
    ap.add_argument("--scripted", action="store_true", help="run the prepared demo sentences, then exit")
    ap.add_argument("--no-pause", action="store_true", help="with --scripted, do not wait for Enter between sentences")
    ap.add_argument("--text", help="run one request, then exit")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--all", action="store_true", help="list all 40 fields of each command, including empty ones")
    ap.add_argument("--split", action="store_true",
                    help="model terminal: show only model output and send it to the safety terminal")
    ap.add_argument("--safety", action="store_true",
                    help="safety terminal: run the decision layer on what the model terminal sends (loads no model)")
    a = ap.parse_args()
    global SHOW_ALL
    SHOW_ALL = a.all
    if a.safety:
        try:
            safety_view()
        except KeyboardInterrupt:
            print()
        return

    print(c("Havells washer SLM — on-device demo", "1;36"))
    print(c("Text → small language model → 40-field command → deterministic decision layer. No hardware is driven.", "2"))
    models = []
    for cls, key in ((BertMini, "bert"), (Student, "student")):
        if a.model in ("both", key):
            t = time.perf_counter()
            m = cls(a.threads)
            print(f"  loaded {m.name}: {m.size:.1f} MB in {time.perf_counter() - t:.1f} s")
            models.append(m)
    for m in models:                      # warm-up so the first timed request is representative
        m("start the wash")

    if a.text:
        show(models, a.text, a.split)
        return
    if a.scripted:
        for s in SCRIPTED:
            show(models, s, a.split)
            if sys.stdin.isatty() and not a.no_pause:
                try:
                    input(c("  [Enter] next", "2"))
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
        return
    print(c("\nType a washer request (empty line or Ctrl+C to quit).", "2"))
    while True:
        try:
            text = input(c("\n> ", "1;36")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        show(models, text, a.split)


if __name__ == "__main__":
    main()
