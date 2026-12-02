"""Schema-10 helpers shared by the v10 evaluation and training scripts.

The v10 dataset (friend's, proprietary, never committed) ships its contract in `schema/`. Its v8 module imports
`lloyd_catalogue_inventory`, which is not in the download; we rebuild that module at runtime from the programme and
option code blocks in the bundled field guide, so no catalogue data is copied into this repo.

Scoring follows the dataset README: whole-command exact match on the full 40-field object (or {"reject": true}).
"""
import copy
import json
import re
import sys
import types
from collections import defaultdict
from pathlib import Path

LIST_FIELDS = ("options", "disabled_options")
CONTROL_ONLY = ("STOP", "RESUME", "CANCEL")


def load_contract(dataset_root):
    root = Path(dataset_root)
    guide = next((root / "schema").glob("command-schema-v10-field-guide-*.md")).read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)```", guide, re.S)
    progs = [w for w in re.split(r"[\s,]+", blocks[0]) if w]
    funcs = [w for w in re.split(r"[\s,]+", blocks[1]) if w and w != "ACTIVE_SOAK"]
    shim = types.ModuleType("lloyd_catalogue_inventory")
    shim.PROGRAMMES, shim.FUNCTIONS = progs, funcs
    sys.modules["lloyd_catalogue_inventory"] = shim
    sys.path.insert(0, str(root / "schema"))
    import command_contract_v10 as c10
    return c10


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def is_reject(o):
    return isinstance(o, dict) and o.get("reject") is True


def canonical(o):
    """Order-insensitive comparable form (option lists are sets)."""
    if is_reject(o):
        return {"reject": True}
    o = dict(o)
    for k in LIST_FIELDS:
        o[k] = sorted(o.get(k) or [])
    o["constraints"] = dict(sorted((o.get("constraints") or {}).items()))
    return o


def normalise_command(c10, cmd):
    """Deterministic consistency rules applied to any model's decoded command (same for every model):
    sources follow their values, durations imply their stage, pure controls carry no settings."""
    cmd = copy.deepcopy(cmd)
    for field, src in c10.SOURCES.items():
        if cmd.get(field) is None:
            cmd[src] = "UNSPECIFIED"
        elif cmd.get(src) in (None, "UNSPECIFIED"):
            cmd[src] = "USER"
    for stage in ("soak", "dry"):
        if cmd.get(stage + "_duration") is not None and cmd.get(stage) is not True:
            cmd[stage] = True
            if cmd.get(stage + "_source") in (None, "UNSPECIFIED"):
                cmd[stage + "_source"] = "USER"
    if cmd.get("intent") in CONTROL_ONLY:
        cmd = {**copy.deepcopy(c10.DEFAULTS), "intent": cmd["intent"]}
    both = set(cmd.get("options") or []) & set(cmd.get("disabled_options") or [])
    if both:
        cmd["disabled_options"] = [x for x in cmd["disabled_options"] if x not in both]
    return cmd


def score(c10, preds, rows):
    """preds: list of v10 commands (or {"reject": True}); rows: dataset rows."""
    n = len(rows)
    em = valid = 0
    field_ok = defaultdict(int)
    tp, fp, fn, sup = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    rej_tp = rej_fp = rej_fn = 0
    fields = list(c10.DEFAULTS)
    for p, r in zip(preds, rows):
        g = r["output"]
        gc, pc = canonical(g), canonical(p)
        em += gc == pc
        try:
            c10.validate_output(p)
            valid += 1
        except Exception:
            pass
        gi = "REJECT" if is_reject(g) else g["intent"]
        pi = "REJECT" if is_reject(p) else p.get("intent")
        sup[gi] += 1
        if gi == pi:
            tp[gi] += 1
        else:
            fp[pi] += 1
            fn[gi] += 1
        rej_tp += gi == "REJECT" and pi == "REJECT"
        rej_fp += gi != "REJECT" and pi == "REJECT"
        rej_fn += gi == "REJECT" and pi != "REJECT"
        if not is_reject(g):
            for k in fields:
                field_ok[k] += (not is_reject(p)) and pc.get(k) == gc.get(k)
    acc_rows = sum(1 for r in rows if not is_reject(r["output"]))
    f1 = {}
    for c in sup:
        pr = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rc = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1[c] = round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0
    return {
        "n": n, "exact_match": em, "exact_match_pct": round(em / n * 100, 2),
        "intent_accuracy_pct": round(sum(tp.values()) / n * 100, 2),
        "intent_macro_f1": round(sum(f1.values()) / len(f1), 4),
        "valid_commands_pct": round(valid / n * 100, 2),
        "reject": {"support": sup["REJECT"], "recall": round(rej_tp / max(1, rej_tp + rej_fn), 4),
                   "false_rejects": rej_fp},
        "field_accuracy_pct_on_non_reject_rows": {k: round(v / max(1, acc_rows) * 100, 2) for k, v in field_ok.items()},
        "intent_f1": dict(sorted(f1.items())),
    }
