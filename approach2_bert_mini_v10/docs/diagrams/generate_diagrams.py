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


# ──────────────────────────────────────────────────────────────────────────────
# 4. Detailed model pipeline: text → tokenizer → embeddings → 4 encoder layers → 39 heads → decoder
#    (stops before the deterministic decision layer). Hand-drawn style.
# ──────────────────────────────────────────────────────────────────────────────
Y_W, G_A, B_E, R_H, GR = "#ffec99", "#b2f2bb", "#a5d8ff", "#ffc9c9", "#e9ecef"


def stacked(s, x, y, w, h, label, fill, n=4, dx=10, dy=-10, **kw):
    """n-1 faded copies behind the main box (one per head), like a stack of cards."""
    for i in range(n - 1, 0, -1):
        b = s.box(x + i * dx, y + i * dy, w, h, fill=fill, stroke="#868e96", stroke_width=1)
        b["opacity"] = 45
    return s.box(x, y, w, h, label, fill=fill, **kw)


def plus(s, x, y):
    return s.box(x, y, 54, 54, "+", fill=WHITE, shape="ellipse", size=28)


def model_pipeline():
    s = Scene()
    title(s, 40, 24, "Approach 2 (V10.5) — inside the model: from text to a 40-field command",
          "BERT-mini encoder (4 layers · 4 heads · d_model 256 · d_ff 1024 · 11.18 M parameters) · 39 output heads · decoder  "
          "—  stops before the deterministic safety gate")

    # ── Row 1: overview ───────────────────────────────────────────────────────
    y, h = 150, 120
    inp = s.box(40, y, 200, h, "Input text\n\n\"Wash my cotton clothes\nat 40 degrees\"", fill=WHITE, size=15)
    tok = s.box(300, y, 210, h, "WordPiece tokenizer\n\n30,522-piece vocab\nadds [CLS] … [SEP]", fill=GR, size=16)
    emb = s.box(570, y, 210, h, "Embeddings ①\n\ntoken + position\n+ segment → LayerNorm", fill=B_E, size=16)
    enc = s.box(840, y - 10, 230, h + 20, "Encoder layer ②\n× 4\n\nself-attention ③ + FFN\n(+ residual, LayerNorm)", fill="#ffe8a3", stroke_width=3, size=16)
    cls = s.box(1130, y, 170, h, "[CLS] vector\n\nh_CLS\n1 × 256", fill=B_E, size=16)
    hd = s.box(1360, y, 200, h, "39 output heads ④\n\n36 softmax · 3 sigmoid\n296 logits", fill=R_H, size=16)
    dec = s.box(1620, y, 200, h, "Decoder ④\n\nargmax · threshold\n+ normalise_command", fill=R_H, size=16)
    out = s.box(1880, y, 220, h, "Model output\n\n40-field v10 command\nor {\"reject\": true}", fill=G_A, size=16)
    gate = s.box(2160, y, 190, h, "Deterministic\nsafety gate\n\n(next stage —\nnot in this diagram)", fill=WHITE, stroke=GREY, color=MUTED,
                 stroke_style="dashed", size=14)
    s.arrow(inp, tok, "text")
    s.arrow(tok, emb, "ids\n[1, s]")
    s.arrow(emb, enc, "s × 256")
    s.arrow(enc, cls, "s × 256")
    s.arrow(cls, hd, "1 × 256")
    s.arrow(hd, dec, "logits")
    s.arrow(dec, out, "JSON")
    s.arrow(out, gate, dashed=True, color=GREY)

    # worked example under the row
    ex = ("Example:  [CLS] wash my cotton clothes at 40 degrees [SEP]  →  ids [101, 9378, 2026, 6557, 4253, 2012, 2871, 5445, 102]  (s = 9)"
          "  →  9 × 256  →  h_CLS  →  intent START_CYCLE (p 1.00) · load_type COTTON · temperature 40  →  START_CYCLE, COTTON, 40 °C")
    s.text(40, 300, ex, size=15, color=MUTED)

    # ── Panels (bottom-up data flow, like the reference) ─────────────────────
    top, bot = 370, 1330
    s.zone(40, top, 500, bot - top, "① Embeddings  ·  7.95 M parameters (71 %)", stroke=GREY, color=DARK, size=17)
    s.zone(580, top, 520, bot - top, "② Encoder layer  ·  × 4, own weights  ·  790 k each", stroke=GREY, color=DARK, size=17)
    s.zone(1140, top, 580, bot - top, "③ Multi-head self-attention  ·  h = 4, d_k = d_v = 64", stroke=GREY, color=DARK, size=17)
    s.zone(1760, top, 590, bot - top, "④ Output heads + decoder  ·  76 k parameters", stroke=GREY, color=DARK, size=17)

    # ① Embeddings
    ids = s.box(90, 1230, 400, 60, "input_ids  [101, 9378, …, 102]\n+ attention_mask  [1, 1, …, 1]", fill=WHITE, size=15)
    te = s.box(60, 1090, 140, 90, "Token\n30,522 × 256", fill=B_E, size=15)
    pe = s.box(220, 1090, 140, 90, "Position\n512 × 256\n(learned)", fill=B_E, size=15)
    se = s.box(380, 1090, 130, 90, "Segment\n2 × 256", fill=B_E, size=15)
    for b in (te, pe, se):
        s.arrow(ids, b, side=("top", "bottom"))
    p1 = plus(s, 263, 960)
    for b in (te, pe, se):
        s.arrow(b, p1, side=("top", "bottom"))
    ln0 = s.box(200, 830, 180, 60, "LayerNorm", fill=WHITE, size=16)
    s.arrow(p1, ln0, side=("top", "bottom"))
    x0 = s.box(170, 700, 240, 70, "X   s × 256\n(one 256-d vector per token)", fill=B_E, size=15)
    s.arrow(ln0, x0, side=("top", "bottom"))
    s.text(70, 440, "Each token id picks one row of the token table;\nits position picks one row of the position table;\n"
                    "the three rows are added element-wise.\n\nBERT uses LEARNED positions (not sinusoids).\n"
                    "Only ~10 of the 30,522 rows are read per\nrequest — why INT4/INT8 embeddings are cheap.", size=15, color=MUTED)

    # ② Encoder layer
    xin = s.box(720, 1240, 240, 54, "X   s × 256", fill=B_E, size=16)
    mha = s.box(690, 1100, 300, 80, "Multi-head\nself-attention ③", fill=G_A, size=17)
    s.arrow(xin, mha, side=("top", "bottom"))
    p2 = plus(s, 813, 1010)
    s.arrow(mha, p2, side=("top", "bottom"))
    s.arrow(xin, p2, "residual", side=("left", "left"), via=[(640, 1267), (640, 1037)], color=GREY, dashed=True, size=13)
    ln1 = s.box(750, 920, 180, 54, "LayerNorm", fill=WHITE, size=16)
    s.arrow(p2, ln1, side=("top", "bottom"))
    f1 = s.box(720, 810, 240, 60, "Linear 256 → 1024", fill=Y_W, size=16)
    s.arrow(ln1, f1, side=("top", "bottom"))
    ge = s.box(780, 720, 120, 46, "GELU", fill=WHITE, size=16)
    s.arrow(f1, ge, side=("top", "bottom"))
    f2 = s.box(720, 610, 240, 60, "Linear 1024 → 256", fill=Y_W, size=16)
    s.arrow(ge, f2, side=("top", "bottom"))
    s.text(975, 618, "input kept\nINT16 in the\ndeployed model", size=13, color=RED)
    p3 = plus(s, 813, 520)
    s.arrow(f2, p3, side=("top", "bottom"))
    s.arrow(ln1, p3, "residual", side=("left", "left"), via=[(640, 947), (640, 547)], color=GREY, dashed=True, size=13)
    ln2 = s.box(750, 440, 180, 50, "LayerNorm", fill=WHITE, size=16)
    s.arrow(p3, ln2, side=("top", "bottom"))
    s.text(960, 448, "→ next layer\n(s × 256)", size=14, color=MUTED)
    s.text(975, 830, "feed-forward\nnetwork (FFN),\nper token", size=13, color=MUTED)

    # ③ Multi-head attention
    xa = s.box(1310, 1250, 240, 50, "X   s × 256", fill=B_E, size=16)
    wq = stacked(s, 1190, 1110, 130, 60, "W_Q\n256 × 64", Y_W, size=15)
    wk = stacked(s, 1365, 1110, 130, 60, "W_K\n256 × 64", Y_W, size=15)
    wv = stacked(s, 1540, 1110, 130, 60, "W_V\n256 × 64", Y_W, size=15)
    for b in (wq, wk, wv):
        s.arrow(xa, b, side=("top", "bottom"))
    att = stacked(s, 1220, 920, 420, 110, "softmax( Q·Kᵀ / √64  +  mask ) · V\n\none head:  s × s weights  →  s × 64", G_A, size=17)
    s.arrow(wq, att, "Q", side=("top", "bottom:0.15"))
    s.arrow(wk, att, "K", side=("top", "bottom:0.5"))
    s.arrow(wv, att, "V", side=("top", "bottom:0.85"))
    cc = s.box(1300, 770, 260, 60, "Concat 4 heads → s × 256", fill=B_E, size=16)
    s.arrow(att, cc, "4 × (s × 64)", side=("top", "bottom"))
    wo = s.box(1340, 650, 180, 60, "W_O\n256 × 256", fill=Y_W, size=15)
    s.arrow(cc, wo, side=("top", "bottom"))
    ao = s.box(1310, 540, 240, 50, "s × 256  → Add & LayerNorm", fill=WHITE, size=15)
    s.arrow(wo, ao, side=("top", "bottom"))
    s.text(1170, 430, "4 heads in parallel, each with its own W_Q, W_K, W_V\n(the stacked cards). mask = −∞ on padding tokens,\n"
                      "so padding never receives attention.\nScores Q·Kᵀ stay FP32 in the deployed model.", size=14, color=MUTED)
    s.arrow(mha, att, "details", side=("right", "left"), color=MUTED, dashed=True, size=15)

    # ④ Heads + decoder (top-down)
    hc = s.box(1955, 430, 200, 54, "h_CLS   1 × 256", fill=B_E, size=16)
    sm = s.box(1780, 540, 330, 250, "36 softmax heads  ·  Linear 256 → n\n\n19 value heads, e.g.\nintent 25  (24 intents + REJECT)\n"
                                    "program_concept 62 · load_type 8\ntemperature 9 · spin_speed 12\n"
                                    "+ 15 source heads (USER / INFERRED)\n+ 2 restriction heads (NOT_HOT …)\n= 253 logits",
               fill=R_H, size=14, label_valign="top")
    sg = s.box(2130, 540, 200, 250, "3 sigmoid heads\n(multi-label)\n\noptions 20\ndisabled_options 20\nconstraints 3\n\n= 43 logits",
               fill=R_H, size=14, label_valign="top")
    s.arrow(hc, sm, side=("bottom", "top"))
    s.arrow(hc, sg, side=("bottom", "top"))
    am = s.box(1800, 850, 290, 70, "argmax per head\n→ one value per field", fill=WHITE, size=15)
    th = s.box(2140, 850, 180, 70, "p ≥ 0.5\n→ list of labels", fill=WHITE, size=15)
    s.arrow(sm, am, side=("bottom", "top"))
    s.arrow(sg, th, side=("bottom", "top"))
    rj = s.box(1830, 980, 230, 90, "intent = REJECT ?", fill=WHITE, shape="diamond", size=15)
    s.arrow(am, rj, side=("bottom", "top"))
    rej = s.box(1790, 1130, 150, 60, "{\"reject\": true}", fill=GR, size=15)
    s.arrow(rj, rej, "yes", side=("bottom:0.5", "top"), size=13)
    nc = s.box(1990, 1105, 340, 100, "normalise_command\nsources follow values · durations\nimply stages · controls carry no settings",
               fill=WHITE, size=14)
    s.arrow(rj, nc, "no", side=("right", "top:0.3"), via=[(2096, 1025)], size=13)
    s.arrow(th, nc, side=("bottom", "top:0.75"))
    res = s.box(1785, 1240, 545, 64, "{\"intent\": \"START_CYCLE\", \"load_type\": \"COTTON\",\n\"temperature\": 40, …}   (all 40 fields)",
                fill=G_A, size=14)
    s.arrow(nc, res, side=("bottom", "top:0.75"))
    s.arrow(rej, res, side=("bottom", "top:0.1"))

    s.box(40, 1370, 2310, 60, "11.18 M parameters  ·  FP32 44.8 MB  →  INT8 weights + INT8 activations, INT16 FFN-down input: 11.7 MB ONNX  "
                              "·  sentence ≤ 64 tokens  ·  one forward pass per request", fill=DARK, stroke=DARK, color=WHITE, size=18)

    for el in s.elements:  # hand-drawn look
        if el["type"] in ("rectangle", "ellipse", "diamond", "arrow"):
            el["roughness"] = 1
        if el["type"] == "text":
            el["fontFamily"] = 5
    s.save(HERE / "model_pipeline.excalidraw")


if __name__ == "__main__":
    architecture()
    safety_gate()
    deployment()
    model_pipeline()
    print("wrote", sorted(p.name for p in HERE.glob("*.excalidraw")))
