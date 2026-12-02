"""Generate the Approach 2 architecture diagrams as editable Excalidraw scenes.

    python generate_diagrams.py        # writes *.excalidraw next to this file
    sh render_all.sh                   # renders every scene to SVG with @excalidraw/cli

Open any .excalidraw file on https://excalidraw.com to edit it by hand.
"""
import random
from pathlib import Path

from excalidraw_lib import Scene

random.seed(7)  # stable output -> clean git diffs
HERE = Path(__file__).resolve().parent

RED, RED_SOFT, PINK = "#c8102e", "#e8596e", "#f6c9d1"
DARK, GREY, MUTED = "#2b2f36", "#9aa0a6", "#5f6368"
GREEN, AMBER, ROSE = "#2f9e44", "#f08c00", "#e03131"
BLUE, BLUE_SOFT = "#1971c2", "#dbe9fb"
WHITE = "#ffffff"


def title(s, x, y, main, sub):
    s.text(x, y, main, size=34, color=DARK)
    s.text(x, y + 50, sub, size=18, color=MUTED)


def legend(s, x, y, items):
    for i, (fill, stroke, label) in enumerate(items):
        s.box(x, y + i * 34, 26, 22, fill=fill, stroke=stroke, rounded=True)
        s.text(x + 38, y + i * 34 + 1, label, size=15, color=MUTED)


# ──────────────────────────────────────────────────────────────────────────────
# 1. End-to-end architecture
# ──────────────────────────────────────────────────────────────────────────────
def architecture():
    s = Scene()
    title(s, 40, 24, "Approach 2 (v10) — from language to a validated machine command",
          "BERT-mini encoder · 40-field v10 command + REJECT (Exp V10.5) · deterministic safety gate · ESP32-S3 N32R16V target")
    legend(s, 1500, 24, [(RED, RED, "Neural model (ESP-DL on target · pending)"),
                         (DARK, DARK, "Deterministic core (Python ref. · C++ port)"),
                         (GREEN, GREEN, "Accepted output"),
                         (AMBER, AMBER, "Held / rejected (no actuation)")])

    inp = s.box(40, 250, 210, 140, "User request\n\ntext input\n(voice is transcribed\nupstream)", fill=WHITE, stroke=DARK, size=17)

    s.zone(290, 150, 1200, 330, "MODEL INFERENCE  ·  runs per request", stroke=RED_SOFT, color=RED)
    tok = s.box(320, 250, 220, 140, "WordPiece tokenizer\n\nbert-mini vocab\n→ input_ids + mask\n[1, ≤ 64]", fill=DARK, stroke=DARK, color=WHITE, size=17)
    enc = s.box(600, 220, 250, 200, "BERT-mini encoder\n\n4 transformer layers\n4 attention heads\nhidden size 256\n11.2 M parameters", fill=RED, stroke=RED, color=WHITE, size=18)
    heads = s.box(940, 200, 250, 240, "39 heads · 296 logits", fill=RED, stroke=RED, color=WHITE, size=18, label_valign="top")
    for i, lab in enumerate(["Intent (24 + REJECT)\nProgramme (61)", "Temperature · Spin · Water\nDurations · Modes", "Options (20) · Constraints\nsources USER / INFERRED"]):
        s.box(955, 250 + i * 62, 220, 54, lab, fill=RED_SOFT, stroke=WHITE, color=WHITE, size=14, stroke_width=1)
    dec = s.box(1270, 250, 200, 140, "Decoder\n\nargmax · sigmoid\n+ normalise_command\n→ 40-field command", fill=PINK, stroke=RED_SOFT, color=DARK, size=16)

    s.arrow(inp, tok)
    s.arrow(tok, enc)
    s.arrow(enc, heads, "[CLS]")
    s.arrow(heads, dec, "logits")

    s.zone(290, 540, 900, 270, "DETERMINISTIC DECISION LAYER  ·  Python reference · C++11 port · Studio TS",
           stroke=GREY, color=MUTED, title_pos="bottom")
    rules = s.box(320, 590, 250, 130, "Grounding\n\nnumbers · programme · stages\nnegated value → restriction", fill=DARK, stroke=DARK, color=WHITE, size=16)
    res = s.box(620, 590, 250, 130, "Request checks\n\nstop words · questions\nselect-only · either/or", fill=DARK, stroke=DARK, color=WHITE, size=16)
    gate = s.box(920, 590, 250, 130, "v10 safety gate\n\nREJECT · STOP first\nderives motor / heater", fill=DARK, stroke=DARK, color=WHITE, size=16)
    s.arrow(rules, res)
    s.arrow(res, gate)

    s.arrow(dec, rules, "40-field command or REJECT", side=("bottom", "top"), via=[(1370, 510), (445, 510)])
    s.arrow(inp, rules, "original text", side=("bottom", "left"), via=[(145, 655)])

    ctx = s.box(620, 860, 550, 70, "Device profile (programmes · ranges)  +  machine state", fill=BLUE_SOFT, stroke=BLUE, color=BLUE, size=17)
    s.arrow(ctx, res, side=("top:0.227", "bottom"), color=BLUE)
    s.arrow(ctx, gate, side=("top:0.773", "bottom"), color=BLUE)

    ok = s.box(1250, 580, 240, 72, "ACCEPTED\nvalidated v10 command", fill=GREEN, stroke=GREEN, color=WHITE, size=17)
    hold = s.box(1250, 658, 240, 72, "HELD / REJECTED\nclarify · no actuator command", fill=AMBER, stroke=AMBER, color=WHITE, size=16)
    s.arrow(gate, ok, side=("right:0.2", "left"))
    s.arrow(gate, hold, side=("right:0.8", "left"))

    fw = s.box(1560, 580, 250, 72, "Firmware command adapter\nre-validates command", fill=WHITE, stroke=DARK, size=16)
    hw = s.box(1560, 700, 250, 72, "Machine controller\nphysical interlocks", fill=WHITE, stroke=DARK, size=16)
    s.arrow(ok, fw)
    s.arrow(fw, hw, side=("bottom", "top"))

    s.box(40, 970, 1770, 64, "The encoder interprets  ·  the gate grounds and validates (default-deny)  ·  the hardware controller executes",
          fill=DARK, stroke=DARK, color=WHITE, size=20)
    s.save(HERE / "approach2_architecture.excalidraw")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Safety gate decision flow
# ──────────────────────────────────────────────────────────────────────────────
def safety_gate():
    s = Scene()
    title(s, 40, 24, "v10 execution safety gate — decision order",
          "Default-deny · the model never authorizes actuation · Python reference = C++ port (golden parity) = Studio")
    legend(s, 1080, 24, [(GREEN, GREEN, "Accept"), (AMBER, AMBER, "Hold for clarification"), (ROSE, ROSE, "Reject")])

    top = s.box(330, 130, 560, 80, "v10 command (or REJECT)  +  original text  +  machine state", fill=BLUE_SOFT, stroke=BLUE, color=BLUE, size=18)
    rows = [
        ("1  Contract validation", "not a valid 40-field v10 command", AMBER, "Hold · invalid_command"),
        ("2  REJECT", "power on/off · other devices · timers\nparallel cycles · impossible values", ROSE, "Reject · nothing dispatched"),
        ("3  Control priority", "STOP (hold, keeps progress) / CANCEL", GREEN, "Accept · motor + heater OFF\nonly the intent is dispatched"),
        ("4  RESUME grounding", "RESUME without resume wording", AMBER, "Hold · ungrounded_resume_intent"),
        ("5  Conflicting request", "stop word / \"on hold\" · \"don't run …\"\na question (\"Can I wash …?\")", AMBER, "Hold · clarify"),
        ("6  Machine state (when known)", "NEW cycle needs idle · RESUME needs paused", AMBER, "Hold · START while running = no-op"),
        ("7  Device profile / range", "programme or option not on machine\ntemp ∉ {20,30,40,60,90} · rpm ∉ {0,400…1500}", ROSE, "Reject"),
        ("8  Deferred or reordered", "\"don't start yet\" · \"dry, then wash\"", AMBER, "Hold · multi-step"),
        ("9  Contradictions", "\"cotton or synthetic\" · two programmes\ncold and hot", AMBER, "Hold · clarify"),
        ("10  Grounding", "numbers · programme · soak/dry must be stated\nnegated value (\"without high spin\") → restriction", None, "suppressed → diagnostics only"),
        ("11  Restriction-only / underspecified", "NOT_HOT/COLD/HIGH/LOW with no value\nSTART with no programme or setting", AMBER, "Hold · clarify"),
        ("12  Select-only / correction wording", "\"select X, don't start\" · \"correcting … from A to B\"", GREEN, "Accept as settings update\nmotor OFF"),
    ]
    prev, y = top, 250
    for name, cond, colr, outcome in rows:
        h = 92
        chk = s.box(330, y, 560, h, f"{name}\n{cond}", fill=WHITE, stroke=DARK, size=15)
        s.arrow(prev, chk, "pass" if prev is not top else "", side=("bottom", "top"), size=13)
        if colr:
            out = s.box(1000, y + 10, 330, h - 20, outcome, fill=colr, stroke=colr, color=WHITE, size=15)
            s.arrow(chk, out, "yes", side=("right", "left"), color=colr, size=13)
        else:
            out = s.box(1000, y + 10, 330, h - 20, outcome, fill=WHITE, stroke=GREY, color=MUTED, size=15, stroke_style="dashed")
            s.arrow(chk, out, side=("right", "left"), color=GREY, dashed=True)
        prev, y = chk, y + h + 32

    dec = s.box(330, y, 560, 120, "13  Decide action\nSTART / NEW / RESUME → EXECUTE_CYCLE (motor ON; heater only\nfrom a stated warm/hot value, heater mode or named\nheating programme) · SET_* / SELECT / QUERY → motor OFF", fill=GREEN, stroke=GREEN, color=WHITE, size=15)
    s.arrow(prev, dec, "pass", side=("bottom", "top"), size=13)
    inv = s.box(330, y + 160, 560, 90, "14  Defence-in-depth invariants\nmotor only for ACCEPTED + EXECUTE_CYCLE + motor intent\nheater never without an authorised cycle", fill=DARK, stroke=DARK, color=WHITE, size=15)
    s.arrow(dec, inv, side=("bottom", "top"))
    s.box(1000, y + 160, 330, 90, "Only an ACCEPTED payload is serialized\nand sent to the firmware adapter", fill=WHITE, stroke=GREEN, color=GREEN, size=15)
    s.save(HERE / "safety_gate_flow.excalidraw")


# ──────────────────────────────────────────────────────────────────────────────
# 3. ESP32-S3 deployment + development path
# ──────────────────────────────────────────────────────────────────────────────
def deployment():
    s = Scene()
    title(s, 40, 24, "Deployment — ESP32-S3-WROOM-2 N32R16V and the development path",
          "Solid border = verified on host / PC  ·  dashed border = pending on hardware  ·  figures from Dec-2026 (Exp V10.5)")

    s.zone(40, 130, 640, 780, "PC / CLOUD DEVELOPMENT  ·  not on the runtime path", stroke=BLUE, color=BLUE)
    kag = s.box(80, 190, 560, 90, "Training on Kaggle GPU (T4)\nExp V10.5 · bert-mini · v10 train + 11 k natural-wording rows", fill=BLUE_SOFT, stroke=BLUE, color=DARK, size=16)
    ev = s.box(80, 320, 560, 90, "Evaluation  (val → select · test sets scored once)\nv10 test 92.3 % · real wording 85.9 % · team fresh set 73.1 %", fill=WHITE, stroke=BLUE, color=DARK, size=16)
    py = s.box(80, 450, 270, 100, "Python reference\n(canonical behaviour)", fill=WHITE, stroke=DARK, size=16)
    st = s.box(370, 450, 270, 100, "Studio (browser)\nTypeScript reference\n+ ONNX diagnostics", fill=WHITE, stroke=DARK, size=16)
    gold = s.box(80, 600, 560, 90, "Golden parity: Python = C++ = Studio TS\nv10 gate 437 · rules 103 · normalise 10 cases", fill=WHITE, stroke=DARK, size=16)
    exp = s.box(80, 760, 560, 110, "Model export path\nPyTorch → ONNX FP32 (parity ✓ V10.5)\n→ INT8 + INT16-FFN PTQ → .espdl  (pending)", fill=WHITE, stroke=GREY, color=DARK, size=16, stroke_style="dashed")
    s.arrow(kag, ev, side=("bottom", "top"))
    s.arrow(ev, py, side=("bottom:0.24", "top"))
    s.arrow(py, gold, side=("bottom", "top:0.24"))
    s.arrow(st, gold, side=("bottom", "top:0.76"))

    s.zone(760, 130, 1000, 780, "ESP32-S3-WROOM-2 N32R16V  ·  runtime", stroke=RED_SOFT, color=RED)
    s.box(800, 180, 920, 64, "Dual-core Xtensa LX7 @ 240 MHz  ·  PIE SIMD  ·  FreeRTOS", fill=DARK, stroke=DARK, color=WHITE, size=17)
    t1 = s.box(800, 280, 200, 80, "Tokenizer\n(C++)", fill=DARK, stroke=DARK, color=WHITE, size=16)
    t2 = s.box(1040, 280, 200, 80, "BERT-mini\nESP-DL INT8+INT16", fill=RED, stroke=RED, color=WHITE, size=16)
    t3 = s.box(1280, 280, 200, 80, "v10 decision core\ngrounding · gate", fill=DARK, stroke=DARK, color=WHITE, size=15)
    t4 = s.box(1520, 280, 200, 80, "Command\n→ controller", fill=GREEN, stroke=GREEN, color=WHITE, size=16)
    s.arrow(t1, t2)
    s.arrow(t2, t3)
    s.arrow(t3, t4)
    flash = s.box(800, 410, 290, 330, "32 MB Octal Flash\n\nfirmware + C++ core\n(compiles for S3 ✓)\n\nINT8+INT16 weights\n11.3 MB (7.8 MB with\nINT4 embeddings)\n(.espdl · pending)\n\nvocab table ≈ 445 KB (const)", fill=WHITE, stroke=RED, color=DARK, size=15, stroke_style="dashed")
    s.box(1115, 410, 290, 330, "16 MB Octal PSRAM\n\nESP-DL activation arena\n≈ ≤ 1 MB at seq ≤ 64 (est.)\n\nlarge scratch buffers", fill=WHITE, stroke=RED, color=DARK, size=15, stroke_style="dashed")
    s.box(1430, 410, 290, 330, "512 KB internal SRAM\n\ntokenizer workspace\nRequestContext 47 KB (static)\ntask stacks\n\nv10 gate uses its own\nregex engine (no std::regex)", fill=WHITE, stroke=RED, color=DARK, size=15, stroke_style="dashed")
    s.box(800, 780, 920, 90, "Per request: text → [1, ≤64] ids → 39 heads → validated command, clarification or REJECT\nPC reference ≈ 5 ms FP32 (1 thread)  ·  on-target latency: to be measured", fill=PINK, stroke=RED_SOFT, color=DARK, size=16)

    s.arrow(gold, flash, side=("right", "left:0.712"), color=DARK)
    s.arrow(exp, flash, side=("right", "left:0.9"), via=[(720, 815), (720, 707)], color=RED, dashed=True)
    s.save(HERE / "esp32_deployment.excalidraw")


if __name__ == "__main__":
    architecture()
    safety_gate()
    deployment()
    print("wrote", sorted(p.name for p in HERE.glob("*.excalidraw")))
