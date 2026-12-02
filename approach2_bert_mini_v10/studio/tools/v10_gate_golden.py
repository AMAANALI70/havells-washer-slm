"""Golden outputs of the Python schema-10 gate / normalise / rules for the TypeScript parity tests.

Reads  src/test/fixtures/v10_gate_cases.json   (hand-written sentences + commands; no dataset rows)
Writes src/test/fixtures/v10_gate_golden.json  (built command + full gate decision / rule output per case)

Needs the reference code and the v10 contract (read-only):
    python tools/v10_gate_golden.py [--exp DIR] [--v10-root DIR]
Defaults: ../SLM/experiments/experiment_v10_1_bert_mini and ../SLM/havells-v10-dataset-20261201
"""
import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=str(STUDIO.parent / "SLM" / "experiments" / "experiment_v10_1_bert_mini"))
    ap.add_argument("--v10-root", default=str(STUDIO.parent / "SLM" / "havells-v10-dataset-20261201"))
    a = ap.parse_args()
    sys.path.insert(0, a.exp)
    import v10_schema as vs
    from v10_gate import V10SafetyGate
    from v10_rules import V10Rules

    c10 = vs.load_contract(a.v10_root)
    cases = json.loads((STUDIO / "src" / "test" / "fixtures" / "v10_gate_cases.json").read_text(encoding="utf-8"))

    def build(case):
        if "raw" in case:
            return copy.deepcopy(case["raw"])
        kw = dict(case["cmd"])
        c = copy.deepcopy(c10.DEFAULTS)
        c.update(**kw)
        c = vs.normalise_command(c10, c)
        c.update(case.get("override", {}))
        return c

    out = {"gate": [], "rules": []}
    failures = []
    for case in cases["gate"]:
        c = build(case)
        gate = V10SafetyGate(c10, case.get("profile"))
        d = gate.evaluate(case["text"], copy.deepcopy(c), device_state=case.get("state"), confidence=case.get("confidence"))
        e = case.get("expect", {})
        got = {"status": d["status"], "motor": d["can_actuate_motor"], "heat": d["can_heat_water"]}
        for k in ("status", "motor", "heat"):
            if k in e and e[k] != got[k]:
                failures.append((case["id"], k, e[k], got[k]))
        for f in e.get("suppressed", []):
            if f not in d["suppressed_fields"]:
                failures.append((case["id"], "suppressed", f, list(d["suppressed_fields"])))
        out["gate"].append({"id": case["id"], "command": c, "decision": d})

    ra = cases["rules_allowed"]
    allowed = {k: (set(c10.PROGRAMS) if v == "ALL" else set(v)) for k, v in ra.items()}
    gate = V10SafetyGate(c10)
    for case in cases["rules"]:
        c = build(case)
        r = V10Rules(c10, allowed, gate=gate)
        o, trace = r.apply(case["text"], copy.deepcopy(c))
        for k, v in case.get("expect", {}).items():
            if o.get(k) != v:
                failures.append((case["id"], k, v, o.get(k)))
        if case.get("expect_trace_empty") and trace:
            failures.append((case["id"], "trace", [], trace))
        out["rules"].append({"id": case["id"], "command": c, "output": o, "trace": [list(t) for t in trace]})

    dst = STUDIO / "src" / "test" / "fixtures" / "v10_gate_golden.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {dst.name}: {len(out['gate'])} gate cases, {len(out['rules'])} rule cases")
    if failures:
        print("EXPECTATION FAILURES (Python reference):")
        for f in failures:
            print("  ", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
