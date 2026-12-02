"""Quantise the Exp 3D.9 checkpoint (FP32) to FP16 / INT8 / INT4 variants and compare them.

Variants
  fp32            baseline, FP32 weights and compute
  fp16            all weights and compute in FP16 (model.half())
  int8_w          INT8 weight-only, symmetric per-output-channel (Linear) / per-row (Embedding); FP32 compute
  int8_dynamic    torch dynamic quantisation: INT8 per-channel Linear weights + INT8 dynamic activations (real
                  fbgemm kernels); embeddings INT8 weight-only
  int8_static     ESP-DL-like W8A8 simulation: INT8 per-channel weights + every Linear input fake-quantised to INT8
                  per-tensor with scales calibrated on 256 TRAIN rows (never val/test)
  int4_w          INT4 weight-only, symmetric per-output-channel / per-row
  int4_g32        INT4 weight-only, group size 32 along the input dimension (FP16 scale per group)
  int4_mixed      INT4 g32 for the encoder Linear layers, INT8 per-row for embeddings and the 31 task heads
  int8_static_a16 int8_static, but the input of each FFN down-projection (layer.N.output.dense, the post-GELU
                  1024-wide activation) kept at INT16 -- chosen from the validation-only sensitivity scan in
                  sensitivity_static.py; ESP-DL supports INT16 layers
  int8_static_a16_emb4  int8_static_a16 + INT4 g32 embedding tables (only ~60 rows are looked up per request,
                  so on-device dequantisation of the table costs almost nothing)

Sizes: "packed" = bytes an embedded runtime needs (INT4 = 2 weights/byte, FP16 scales, biases/LayerNorm FP32,
FP16 variant: everything FP16). Each variant is also written to models/<name>.pt in that packed form and the file
size measured (models/ is gitignored).

Usage (run from this folder):
  python quantize_eval.py --split validation --out results_validation.json
  python quantize_eval.py --split test --out results_test.json --pipeline --audits --user-inputs --latency
"""
import argparse
import contextlib
import copy
import io
import json
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiment_3d_6_revision"
DATA = HERE.parents[2] / "data_v5_leakage_controlled"
sys.path.insert(0, str(EXP / "intent_audit"))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP.parent))
sys.path.insert(0, str(HERE.parent / "eval_tools"))

import evaluate_exp3d_6 as ev  # noqa: E402
from inference_exp3d_6 import WasherInferenceEngine3D6  # noqa: E402

CKPT = HERE.parent / "kaggle_output_v3/output_exp3d_9/best_validation_model.pt"
SPLITS = {"validation": "washing_machine_synthetic_v5_validation_3000.jsonl",
          "test": "washing_machine_synthetic_v5_test_3000.jsonl",
          "train": "washing_machine_synthetic_v5_train_24000.jsonl"}
VARIANTS = ["fp32", "fp16", "int8_w", "int8_dynamic", "int8_static", "int8_static_a16", "int8_static_a16_emb4",
            "int4_w", "int4_g32", "int4_mixed"]


# --------------------------------------------------------------------------------------------- quantisers
def quant_weight(w, bits, group=None):
    """Symmetric quantise-dequantise. Per output row; optional groups along the input dim.
    Returns (dequantised FP32 tensor, int8 codes, fp16 scales)."""
    qmax = 2 ** (bits - 1) - 1
    rows, cols = w.shape
    g = group or cols
    assert cols % g == 0
    wg = w.reshape(rows, cols // g, g)
    scale = (wg.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-12)
    scale = scale.half().float()                       # scales are stored as FP16
    q = torch.round(wg / scale).clamp(-qmax, qmax)
    return (q * scale).reshape(rows, cols), q.reshape(rows, cols).to(torch.int8), scale.reshape(rows, -1).half()


def pack_int4(q):
    u = (q.flatten().to(torch.int16) & 0xF).to(torch.uint8)
    if u.numel() % 2:
        u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)])
    return u[0::2] | (u[1::2] << 4)


def is_head(name):
    return name.startswith(("scalar_heads", "multilabel_heads", "constraint_heads"))


def plan_for(variant, name, module):
    """(bits, group) for a weight tensor, or None to keep it in float."""
    if not isinstance(module, (nn.Linear, nn.Embedding)):
        return None
    if variant == "int8_static_a16_emb4" and isinstance(module, nn.Embedding):
        return 4, 32
    if variant.startswith("int8"):
        return 8, None
    if variant == "int4_w":
        return 4, None
    if variant == "int4_g32":
        return 4, 32
    if variant == "int4_mixed":
        return (8, None) if isinstance(module, nn.Embedding) or is_head(name) else (4, 32)
    return None


class FloatOut(nn.Module):
    """Wrap a model so logits come back as FP32 regardless of internal dtype."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids, attention_mask):
        return {k: v.float() for k, v in self.inner(input_ids, attention_mask).items()}


class ActFakeQuant:
    """forward_pre_hook: fake-quantise a Linear input to INT8 per-tensor with a calibrated scale."""

    def __init__(self, bits=8):
        self.amax = 0.0
        self.calibrating = True
        self.qmax = 2 ** (bits - 1) - 1

    def __call__(self, module, args):
        x = args[0]
        if self.calibrating:
            self.amax = max(self.amax, float(x.detach().abs().max()))
            return None
        s = max(self.amax, 1e-12) / self.qmax
        return (torch.round(x / s).clamp(-self.qmax, self.qmax) * s,)


def build_variant(variant, base, tok, calib_texts):
    """Returns (model for inference, packed_state for saving, packed_bytes)."""
    if variant == "fp32":
        sd = {k: v.clone() for k, v in base.state_dict().items()}
        return base, sd, sum(v.numel() * 4 for v in sd.values())
    if variant == "fp16":
        m = copy.deepcopy(base).half().eval()
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        return FloatOut(m), sd, sum(v.numel() * 2 for v in sd.values())

    m = copy.deepcopy(base).eval()
    packed, nbytes, quantised = {}, 0, set()
    for name, mod in m.named_modules():
        p = plan_for(variant, name, mod)
        if p is None:
            continue
        bits, group = p
        with torch.no_grad():
            deq, q, scale = quant_weight(mod.weight.data, bits, group)
            mod.weight.data.copy_(deq)
        codes = pack_int4(q) if bits == 4 else q
        packed[name + ".weight"] = {"codes": codes, "scale": scale, "shape": list(q.shape), "bits": bits,
                                    "group": group}
        nbytes += codes.numel() + scale.numel() * 2
        quantised.add(name + ".weight")
    for k, v in m.state_dict().items():
        if k not in quantised:
            packed[k] = v.clone()
            nbytes += v.numel() * 4

    if variant == "int8_dynamic":
        qm = torch.ao.quantization.quantize_dynamic(
            m, {nn.Linear: torch.ao.quantization.per_channel_dynamic_qconfig}, dtype=torch.qint8)
        return qm.eval(), packed, nbytes
    if variant.startswith("int8_static"):
        hooks = []
        for name, mod in m.named_modules():
            if isinstance(mod, nn.Linear):
                a16 = variant != "int8_static" and re.search(r"layer\.\d+\.output\.dense$", name)
                h = ActFakeQuant(16 if a16 else 8)
                mod.register_forward_pre_hook(h)
                hooks.append(h)
        with torch.no_grad():
            for t in calib_texts:                     # batch 1: no padding tokens in the statistics
                enc = tok([t], truncation=True, max_length=96, return_tensors="pt")
                m(enc["input_ids"], enc["attention_mask"])
        for h in hooks:
            h.calibrating = False
        return m, packed, nbytes
    return m, packed, nbytes


# --------------------------------------------------------------------------------------------- metrics
def run_model(model, tok, rows):
    outs = []
    with torch.no_grad():
        for s in range(0, len(rows), 64):
            enc = tok([r["input"] for r in rows[s:s + 64]], padding=True, truncation=True, max_length=96,
                      return_tensors="pt")
            o = model(enc["input_ids"], enc["attention_mask"])
            outs.append({k: v.float() for k, v in o.items()})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def decode(out, meta, cfg):
    """Per-row tuple of all 31 head decisions."""
    opt_thr, dis_thr = cfg["decoding"]["options_thresholds"], cfg["decoding"]["disabled_options_threshold"]
    opts, diss = meta["multilabel_vocab"]["options"], meta["multilabel_vocab"]["disabled_options"]
    n = out["intent"].shape[0]
    op, dp = torch.sigmoid(out["options"]), torch.sigmoid(out["disabled_options"])
    rows = []
    for b in range(n):
        d = {k: ev.norm_scalar(v[out[k][b].argmax().item()]) for k, v in meta["scalar_vocab"].items()}
        d["options"] = sorted(l for j, l in enumerate(opts) if op[b][j] >= opt_thr.get(l, 0.35))
        d["disabled_options"] = sorted(l for j, l in enumerate(diss) if dp[b][j] >= dis_thr)
        for k, v in meta["constraint_vocab"].items():
            d["constraint::" + k] = ev.norm_scalar(v[out["constraint::" + k][b].argmax().item()])
        rows.append(d)
    return rows


def model_metrics(preds, rows, meta, ref_preds=None):
    n = len(rows)
    head_ok = defaultdict(int)
    tp, fp, fn, sup = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    em = em_nc = c_rows = c_ok = agree_all = agree_intent = 0
    for i, (p, r) in enumerate(zip(preds, rows)):
        g = r["output"]
        gc = g.get("constraints") or {}
        gold = {k: ev.norm_scalar(g.get(k)) for k in meta["scalar_vocab"]}
        gold["options"] = sorted(g.get("options") or [])
        gold["disabled_options"] = sorted(g.get("disabled_options") or [])
        for k in meta["constraint_vocab"]:
            gold["constraint::" + k] = ev.norm_scalar(gc.get(k))
        wrong = [k for k in gold if p[k] != gold[k]]
        for k in gold:
            head_ok[k] += p[k] == gold[k]
        em += not wrong
        em_nc += not [k for k in wrong if not k.startswith("constraint::")]
        has_c = any(v is not None for v in gc.values())
        c_rows += has_c
        c_ok += has_c and not [k for k in wrong if k.startswith("constraint::")]
        gi, pi = gold["intent"], p["intent"]
        sup[gi] += 1
        if gi == pi:
            tp[gi] += 1
        else:
            fp[pi] += 1
            fn[gi] += 1
        if ref_preds is not None:
            agree_all += p == ref_preds[i]
            agree_intent += p["intent"] == ref_preds[i]["intent"]
    f1 = []
    for c in sup:
        pr = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0
        rc = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    res = {"strict_em": round(em / n * 100, 2), "em_excl_constraints": round(em_nc / n * 100, 2),
           "intent_accuracy": round(head_ok["intent"] / n * 100, 2), "intent_macro_f1": round(sum(f1) / len(f1), 4),
           "constraint_rows_correct": f"{c_ok}/{c_rows}",
           "mean_head_accuracy": round(sum(head_ok.values()) / (n * len(head_ok)) * 100, 3),
           "per_head_accuracy": {k: round(v / n * 100, 2) for k, v in sorted(head_ok.items())}}
    if ref_preds is not None:
        res["agree_with_fp32_all_heads"] = round(agree_all / n * 100, 2)
        res["agree_with_fp32_intent"] = round(agree_intent / n * 100, 2)
    return res


def pipeline_metrics(eng, rows):
    from eval_pipeline import compare
    em = em_nc = intent = 0
    gate = defaultdict(int)
    for r in rows:
        res = eng.predict(r["input"], evaluate_gate=True)
        w = compare(res["resolved_predictions"], r["output"])
        em += not w
        em_nc += not [k for k in w if not k.startswith("constraint::")]
        intent += res["resolved_predictions"].get("intent") == r["output"]["intent"]
        gate[res["gate_decision"]["status"]] += 1
    n = len(rows)
    return {"em": round(em / n * 100, 2), "em_excl_constraints": round(em_nc / n * 100, 2),
            "intent_accuracy": round(intent / n * 100, 2), "gate_status_counts": dict(gate)}


def audit_metrics(eng):
    import run_final_contract_audit as audit
    from candidate_intent_resolver import CandidateIntentResolver, CandidateGateAdapter
    res = {}
    for suite in ("audit_cases.json", "adversarial_cases_v2.json"):
        cases = json.load((EXP / "intent_audit" / suite).open(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            agg, _ = audit.evaluate_suite(suite, cases, eng, CandidateIntentResolver(), CandidateGateAdapter())
        res[suite] = {"n": agg["total_cases"], "intent": agg["intent_accuracy"]["correct"],
                      "gate": agg["gate_outcome_match"]["correct"], "exact": agg["command_exact_match"]["correct"],
                      "unsafe_actuations": agg["safety_audit"]["unsafe_actuations"]["count"],
                      "unsafe_approvals": agg["safety_audit"]["unsafe_approvals"]["count"]}
    return res


def user_input_results(eng, lines):
    out = []
    for t in lines:
        g = eng.predict(t, evaluate_gate=True)["gate_decision"]
        out.append({"status": g["status"], "action": g["action"],
                    "dispatched": {k: v for k, v in g["dispatched_payload"].items() if v is not None}})
    return out


def latency(model, tok, texts, threads):
    torch.set_num_threads(threads)
    encs = [tok([t], truncation=True, max_length=96, return_tensors="pt") for t in texts]
    times = []
    with torch.no_grad():
        for e in encs[:20]:
            model(e["input_ids"], e["attention_mask"])
        for e in encs:
            t0 = time.perf_counter()
            model(e["input_ids"], e["attention_mask"])
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    torch.set_num_threads(8)
    return {"median_ms": round(statistics.median(times), 2), "p95_ms": round(times[int(len(times) * 0.95)], 2)}


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--audits", action="store_true")
    ap.add_argument("--user-inputs", action="store_true")
    ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(0)
    eng = WasherInferenceEngine3D6(checkpoint_path=str(CKPT), enforce_checkpoint_sha=False)
    base, tok, meta, cfg = eng.model, eng.tokenizer, eng.metadata, eng.config
    torch.set_num_threads(8)
    rows = [json.loads(l) for l in (DATA / SPLITS[a.split]).open(encoding="utf-8")]
    train = [json.loads(l) for l in (DATA / SPLITS["train"]).open(encoding="utf-8")]
    rnd = random.Random(13)
    calib = [r["input"] for r in rnd.sample(train, 256)]
    lat_texts = [r["input"] for r in rnd.sample(train, 300)]
    user_lines = [l.strip() for l in (HERE.parent / "user_inputs/inputs_2026_12_01.txt").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    (HERE / "models").mkdir(exist_ok=True)

    results, ref_preds, ref_user = {}, None, None
    for v in a.variants.split(","):
        t0 = time.time()
        model, packed, nbytes = build_variant(v, base, tok, calib)
        model.eval()
        fpath = HERE / "models" / f"exp3d_9_{v}.pt"
        torch.save(packed, fpath)
        preds = decode(run_model(model, tok, rows), meta, cfg)
        if v == "fp32":
            ref_preds = preds
        r = {"packed_bytes": nbytes, "packed_mb": round(nbytes / 1e6, 2), "file_mb": round(fpath.stat().st_size / 1e6, 2),
             "compression_vs_fp32": None, "model": model_metrics(preds, rows, meta, ref_preds)}
        if a.pipeline or a.audits or a.user_inputs:
            eng.model = model
            if a.pipeline:
                r["pipeline"] = pipeline_metrics(eng, rows)
            if a.audits:
                r["audits"] = audit_metrics(eng)
            if a.user_inputs:
                ui = user_input_results(eng, user_lines)
                if v == "fp32":
                    ref_user = ui
                r["user_inputs"] = {"same_gate_status_as_fp32": sum(x["status"] == y["status"] for x, y in zip(ui, ref_user)),
                                    "same_dispatch_as_fp32": sum(x == y for x, y in zip(ui, ref_user)),
                                    "n": len(ui), "accepted": sum(x["status"] == "ACCEPTED" for x in ui),
                                    "differences": [{"id": i + 1, "fp32": y, "variant": x}
                                                    for i, (x, y) in enumerate(zip(ui, ref_user)) if x != y]}
            eng.model = base
        if a.latency:
            r["latency_cpu_batch1"] = {"threads_1": latency(model, tok, lat_texts, 1),
                                       "threads_8": latency(model, tok, lat_texts, 8)}
        results[v] = r
        m = r["model"]
        print(f"{v:13} packed={r['packed_mb']:6.2f}MB file={r['file_mb']:6.2f}MB  strictEM={m['strict_em']:6} "
              f"EMnoC={m['em_excl_constraints']:6} intent={m['intent_accuracy']:6} F1={m['intent_macro_f1']:.4f} "
              f"agreeFP32={m.get('agree_with_fp32_all_heads')}"
              + (f"  pipeEM={r['pipeline']['em']}" if 'pipeline' in r else "")
              + (f"  lat1={r['latency_cpu_batch1']['threads_1']['median_ms']}ms" if 'latency_cpu_batch1' in r else "")
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    for v in results:
        results[v]["compression_vs_fp32"] = round(results["fp32"]["packed_bytes"] / results[v]["packed_bytes"], 2) \
            if "fp32" in results else None
    Path(a.out).write_text(json.dumps({"split": a.split, "n": len(rows), "checkpoint": CKPT.name,
                                       "torch": torch.__version__, "variants": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
