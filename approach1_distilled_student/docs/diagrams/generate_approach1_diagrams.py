"""Generate the two Approach 1 diagrams (simran-kalkeri: TinyStories student distilled from a fine-tuned Qwen3-4B teacher).

    python generate_approach1_diagrams.py
    npx -y @excalidraw/cli render approach1_architecture.excalidraw --out approach1_architecture.svg
    npx -y @excalidraw/cli render approach1_model_pipeline.excalidraw --out approach1_model_pipeline.svg

Same visual language as the Approach 2 diagrams in approach2_bert_mini_v10/docs/diagrams/: the end-to-end view uses
the clean red theme of approach2_architecture.svg, the model view the hand-drawn style of model_pipeline.svg.
Facts come from approach1_distilled_student/README.md, model-frozen/config.json (GPT-Neo), the constrained-decoding and
paraphrase fine-tune scripts, and docs/dataset-lineage-and-accuracy.md. Parameter count: 19,702,528 (computed from the
config: token 50,257 x 256 tied with the LM head, position 2,048 x 256, 8 blocks of 788,992, final LayerNorm).
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "approach2_bert_mini_v10" / "docs" / "diagrams"))
from excalidraw_lib import Scene  # noqa: E402

random.seed(11)

RED, RED_SOFT, PINK = "#c8102e", "#e8596e", "#f6c9d1"
DARK, GREY, MUTED = "#2b2f36", "#9aa0a6", "#5f6368"
GREEN, AMBER = "#2f9e44", "#f08c00"
BLUE, BLUE_SOFT = "#1971c2", "#dbe9fb"
VIOLET, VIOLET_SOFT = "#7048e8", "#e5dbff"
WHITE = "#ffffff"
Y_W, G_A, B_E, R_H, GR, ENC = "#ffec99", "#b2f2bb", "#a5d8ff", "#ffc9c9", "#e9ecef", "#ffe8a3"
COMPACT = '{"i":"START_CYCLE","l":"COTTON","ls":"USER","t":40,"ts":"USER","r":1200,"rs":"USER"}'


def title(s, x, y, main, sub):
    s.text(x, y, main, size=34, color=DARK)
    s.text(x, y + 50, sub, size=18, color=MUTED)


def legend(s, x, y, items):
    for i, (fill, stroke, label) in enumerate(items):
        s.box(x, y + i * 34, 26, 22, fill=fill, stroke=stroke, rounded=True)
        s.text(x + 38, y + i * 34 + 1, label, size=15, color=MUTED)


# ──────────────────────────────────────────────────────────────────────────────
# 1. End-to-end system
# ──────────────────────────────────────────────────────────────────────────────
def architecture():
    s = Scene()
    title(s, 40, 24, "Approach 1 — Qwen teacher → TinyStories student: end-to-end system",
          "Knowledge distillation: a fine-tuned Qwen3-4B parser teaches a 19.7 M causal student that writes compact command JSON · shared decision layer")
    legend(s, 1560, 24, [(VIOLET, VIOLET, "Qwen teacher (offline, training only)"),
                         (RED, RED, "Student model (FP32 today · on-device pending)"),
                         (DARK, DARK, "Deterministic code"),
                         (GREEN, GREEN, "Accepted output"),
                         (AMBER, AMBER, "Held / rejected (no actuation)")])

    s.zone(40, 200, 1830, 240, "KNOWLEDGE DISTILLATION  ·  Qwen teacher → student  ·  offline, never on the device", stroke=VIOLET, color=VIOLET)
    corp = s.box(70, 260, 230, 120, "Teacher corpus\n\n19,200 training draws\n(16,177 unique requests)", fill=WHITE, stroke=DARK, size=15)
    teach = s.box(350, 260, 280, 120, "Qwen3-4B-Instruct\nfine-tuned on the washer schema\n\n= the teacher\n96.1% exact match", fill=VIOLET, stroke=VIOLET, color=WHITE, size=15)
    kd = s.box(680, 260, 330, 120, "Distillation\n\nstudent learns the teacher's answers\n(sequence-level) + the teacher's\ntoken probabilities", fill=VIOLET_SOFT, stroke=VIOLET, color=DARK, size=15)
    frz = s.box(1060, 260, 260, 120, "Frozen student\n\nTinyStories-Instruct\n19.7 M parameters", fill=PINK, stroke=RED_SOFT, color=DARK, size=15)
    ft = s.box(1370, 260, 470, 120, "Paraphrase fine-tune\n\nv10 TRAIN + 7,967 teacher-verified paraphrases\n2 epochs · next-token loss on the command only", fill=PINK, stroke=RED_SOFT, color=DARK, size=15)
    s.arrow(corp, teach)
    s.arrow(teach, kd)
    s.arrow(kd, frz)
    s.arrow(frz, ft)
    s.text(70, 400, "paraphrases are written by Qwen3-4B and kept only if the teacher parses them back to the exact same command  ·  "
                    "the same data pipeline feeds Approach 2", size=14, color=VIOLET)

    inp = s.box(40, 600, 200, 140, "User request\n\ntext input\n(voice is transcribed\nupstream)", fill=WHITE, stroke=DARK, size=16)
    s.zone(280, 490, 1240, 360, "ON-DEVICE STUDENT  ·  runs per request, one token at a time", stroke=RED_SOFT, color=RED)
    pr = s.box(305, 560, 190, 110, "Prompt\n\n\"Request: …\nCommand:\"", fill=DARK, stroke=DARK, color=WHITE, size=16)
    tok = s.box(525, 560, 190, 110, "GPT-2 BPE tokenizer\n\n50,257-token vocab", fill=DARK, stroke=DARK, color=WHITE, size=15)
    st = s.box(745, 530, 260, 200, "TinyStories student\n(GPT-Neo decoder)\n\n8 decoder blocks\n16 attention heads\nhidden size 256\n19.7 M parameters", fill=RED, stroke=RED, color=WHITE, size=16)
    cd = s.box(1035, 540, 250, 180, "Schema-constrained\ngreedy decoding\n\nonly tokens that keep a\nvalid command prefix;\nfinish only if the\nvalidator passes", fill=PINK, stroke=RED_SOFT, color=DARK, size=14)
    ps = s.box(1315, 560, 185, 140, "Parse compact JSON\n\nshort keys → fields\n+ defaults\n→ 40-field command", fill=PINK, stroke=RED_SOFT, color=DARK, size=14)
    s.arrow(inp, pr, side=("right:0.3", "left"))
    s.arrow(pr, tok)
    s.arrow(tok, st, side=("right", "left:0.47"))
    s.arrow(st, cd)
    s.arrow(cd, ps, side=("right", "left:0.43"))
    s.arrow(cd, st, "chosen token appended  ·  repeat ~50–80 times", side=("bottom", "bottom"), via=[(1160, 775), (875, 775)], color=RED, size=14)
    s.arrow(ft, st, "distilled student weights", side=("bottom:0.2", "top:0.5"), via=[(1464, 465), (875, 465)], color=RED, dashed=True, size=14)
    s.text(300, 812, "compact command format, e.g. the expected command for \"Wash my cotton clothes at 40 degrees with 1200 rpm spin\":   " + COMPACT, size=13, color=MUTED)

    s.zone(280, 890, 1240, 210, "DECISION LAYER  ·  shared with Approach 2 · decision_layer/python/", stroke=GREY, color=MUTED, title_pos="bottom")
    gate = s.box(560, 925, 400, 100, "v10 safety gate\n\nREJECT · STOP first · grounding\nholds · derives motor / heater", fill=DARK, stroke=DARK, color=WHITE, size=16)
    ctx = s.box(1000, 1010, 480, 46, "Device profile (programmes · ranges) + machine state", fill=BLUE_SOFT, stroke=BLUE, color=BLUE, size=15)
    s.arrow(ps, gate, "40-field command or REJECT", side=("bottom", "top:0.7"), via=[(1407, 872), (840, 872)], size=14)
    s.arrow(inp, gate, "original text", side=("bottom", "left"), via=[(140, 975)], size=14)
    s.arrow(ctx, gate, side=("left", "right:0.85"), color=BLUE)

    ok = s.box(1600, 880, 250, 72, "ACCEPTED\nvalidated v10 command", fill=GREEN, stroke=GREEN, color=WHITE, size=17)
    hold = s.box(1600, 965, 250, 72, "HELD / REJECTED\nclarify · no actuator command", fill=AMBER, stroke=AMBER, color=WHITE, size=15)
    s.arrow(gate, ok, side=("right:0.15", "left"), via=[(1550, 940), (1550, 916)])
    s.arrow(gate, hold, side=("right:0.55", "left"), via=[(1550, 980), (1550, 1001)])
    fw = s.box(1600, 600, 250, 72, "Firmware command adapter\nre-validates command", fill=WHITE, stroke=DARK, size=15)
    hw = s.box(1600, 720, 250, 72, "Machine controller\nphysical interlocks", fill=WHITE, stroke=DARK, size=15)
    s.arrow(ok, fw, side=("right", "right"), via=[(1890, 916), (1890, 636)])
    s.arrow(fw, hw, side=("bottom", "top"))

    s.box(40, 1140, 1830, 64, "The Qwen teacher teaches offline  ·  the small student writes the command token by token  ·  the shared gate decides  ·  the controller executes",
          fill=DARK, stroke=DARK, color=WHITE, size=20)
    s.save(HERE / "approach1_architecture.excalidraw")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Inside the student model (hand-drawn)
# ──────────────────────────────────────────────────────────────────────────────
def stacked(s, x, y, w, h, label, fill, n=4, dx=10, dy=-10, **kw):
    for i in range(n - 1, 0, -1):
        b = s.box(x + i * dx, y + i * dy, w, h, fill=fill, stroke="#868e96", stroke_width=1)
        b["opacity"] = 45
    return s.box(x, y, w, h, label, fill=fill, **kw)


def plus(s, x, y):
    return s.box(x, y, 54, 54, "+", fill=WHITE, shape="ellipse", size=28)


def model_pipeline():
    s = Scene()
    title(s, 40, 24, "Approach 1 — inside the student model (TinyStories GPT-Neo): text → compact command",
          "Causal decoder (8 blocks · 16 heads · d_model 256 · d_ff 1024 · 19.7 M parameters) · LM head over 50,257 tokens · schema-constrained "
          "greedy decoding · parse  —  stops before the shared decision layer")

    y, h = 150, 120
    inp = s.box(40, y, 190, h, "Input text\n\n\"Wash my cotton clothes\nat 40 degrees with\n1200 rpm spin\"", fill=WHITE, size=14)
    pr = s.box(270, y, 180, h, "Prompt\n\n\"Request: …\nCommand:\"", fill=GR, size=15)
    tok = s.box(490, y, 180, h, "BPE tokenizer\n\nGPT-2 vocab\n50,257 tokens", fill=GR, size=15)
    emb = s.box(710, y, 180, h, "Embeddings ①\n\ntoken + position", fill=B_E, size=15)
    blk = s.box(930, y - 10, 210, h + 20, "Decoder block ②\n× 8\n\ncausal attention + MLP\n(+ residual, LayerNorm)", fill=ENC, stroke_width=3, size=15)
    lm = s.box(1180, y, 180, h, "LM head ③\n\nnext-token scores\n50,257 (tied)", fill=R_H, size=15)
    cd = s.box(1400, y, 200, h, "Constrained\ngreedy pick ④\n\nvalid prefix only", fill=R_H, size=15)
    ps = s.box(1640, y, 190, h, "Parse ⑤\n\ncompact JSON\n→ 40 fields", fill=R_H, size=15)
    out = s.box(1870, y, 200, h, "Model output\n\n40-field v10 command\nor {\"reject\": true}", fill=G_A, size=15)
    gate = s.box(2110, y, 170, h, "Decision layer\n(shared)\n\nnot in this\ndiagram", fill=WHITE, stroke=GREY, color=MUTED, stroke_style="dashed", size=14)
    for a, b in ((inp, pr), (pr, tok), (tok, emb), (emb, blk), (blk, lm), (lm, cd), (cd, ps), (ps, out)):
        s.arrow(a, b)
    s.arrow(out, gate, dashed=True, color=GREY)
    s.arrow(cd, emb, "append the chosen token and run again: one forward pass per generated token (~50–80 per command)", side=("bottom", "bottom"),
            via=[(1500, 330), (800, 330)], color=RED, size=14)

    top, bot = 400, 1330
    s.zone(40, top, 460, bot - top, "① Embeddings  ·  13.4 M parameters (68 %)", stroke=GREY, color=DARK, size=17)
    s.zone(540, top, 520, bot - top, "② Decoder block  ·  × 8  ·  789 k each", stroke=GREY, color=DARK, size=17)
    s.zone(1100, top, 520, bot - top, "③ LM head  ·  ④ constrained decoding", stroke=GREY, color=DARK, size=17)
    s.zone(1660, top, 620, bot - top, "⑤ Parse  ·  how the student was distilled", stroke=GREY, color=DARK, size=17)

    # ① embeddings (bottom-up)
    ids = s.box(80, 1240, 380, 54, "token ids of  Request: … Command:  + output so far", fill=WHITE, size=14)
    te = s.box(70, 1100, 175, 90, "Token\n50,257 × 256\n(shared with LM head)", fill=B_E, size=14)
    pe = s.box(285, 1100, 175, 90, "Position\n2,048 × 256\n(learned)", fill=B_E, size=14)
    s.arrow(ids, te, side=("top:0.3", "bottom"))
    s.arrow(ids, pe, side=("top:0.75", "bottom"))
    p1 = plus(s, 238, 970)
    s.arrow(te, p1, side=("top", "bottom"))
    s.arrow(pe, p1, side=("top", "bottom"))
    x0 = s.box(150, 830, 230, 64, "X   s × 256\n(one 256-d vector per token)", fill=B_E, size=14)
    s.arrow(p1, x0, side=("top", "bottom"))
    s.text(65, 460, "GPT-Neo has no segment embedding and no\nLayerNorm here: each block normalises its\nown input.\n\n"
                    "The token table is used twice: to read\ntokens in, and (transposed) to score\nthe next token out.", size=15, color=MUTED)

    # ② decoder block (bottom-up, pre-LayerNorm)
    xin = s.box(680, 1240, 240, 54, "X   s × 256", fill=B_E, size=16)
    ln1 = s.box(710, 1150, 180, 48, "LayerNorm", fill=WHITE, size=16)
    s.arrow(xin, ln1, side=("top", "bottom"))
    att = stacked(s, 640, 1010, 320, 90, "Causal self-attention\n16 heads · d_k = 16\nglobal / local (window 256), alternating", G_A, n=4, size=14)
    s.arrow(ln1, att, side=("top", "bottom"))
    p2 = plus(s, 773, 920)
    s.arrow(att, p2, side=("top", "bottom"))
    s.arrow(xin, p2, "residual", side=("left", "left"), via=[(590, 1267), (590, 947)], color=GREY, dashed=True, size=13)
    ln2 = s.box(710, 840, 180, 48, "LayerNorm", fill=WHITE, size=16)
    s.arrow(p2, ln2, side=("top", "bottom"))
    f1 = s.box(680, 740, 240, 56, "Linear 256 → 1024", fill=Y_W, size=16)
    s.arrow(ln2, f1, side=("top", "bottom"))
    ge = s.box(740, 660, 120, 44, "GELU", fill=WHITE, size=16)
    s.arrow(f1, ge, side=("top", "bottom"))
    f2 = s.box(680, 570, 240, 56, "Linear 1024 → 256", fill=Y_W, size=16)
    s.arrow(ge, f2, side=("top", "bottom"))
    p3 = plus(s, 773, 480)
    s.arrow(f2, p3, side=("top", "bottom"))
    s.arrow(p2, p3, "residual", side=("left", "left"), via=[(590, 947), (590, 507)], color=GREY, dashed=True, size=13)
    s.text(850, 500, "→ next block\n(after block 8:\nfinal LayerNorm)", size=13, color=MUTED)
    s.text(975, 1110, "causal mask:\neach token sees\nonly earlier\ntokens", size=13, color=RED)

    # ③ LM head + ④ constrained greedy decoding
    hl = s.box(1150, 460, 240, 54, "h of the last token  1 × 256", fill=B_E, size=15)
    lmh = s.box(1130, 570, 280, 70, "× token table ᵀ (256 × 50,257)\n→ 50,257 next-token scores", fill=R_H, size=14)
    s.arrow(hl, lmh, side=("bottom", "top"))
    sofar = s.box(1120, 690, 480, 64, "written so far:   {\"i\":\"START_CYCLE\",\"l\":", fill=WHITE, size=15)
    s.arrow(lmh, sofar, side=("bottom", "top:0.2"))
    mask = s.box(1120, 800, 480, 120, "schema mask: keep only tokens that continue a\nwell-formed v10 command — here only load-type\nvalues: \"COTTON\", \"SYNTHETIC\", \"WOOL\", …\n"
                                      "( \"}\" and end-of-text only when the validator passes )", fill=PINK, size=14)
    s.arrow(sofar, mask, side=("bottom", "top"))
    pick = s.box(1180, 970, 360, 60, "greedy: highest allowed score → \"COTTON\"", fill=G_A, size=15)
    s.arrow(mask, pick, side=("bottom", "top"))
    s.text(1125, 1060, "append, run the model again, repeat until the command\nis complete. Expected command in compact form:", size=14, color=MUTED)
    s.box(1120, 1120, 480, 70, COMPACT.replace(',"t"', ',\n"t"'), fill=WHITE, size=13)
    s.text(1125, 1215, "fresh set: invalid outputs 27 → 0 (frozen), 9 → 0 (fine-tuned)\nwith constrained decoding", size=13, color=RED)

    # ⑤ parse + distillation recipe
    keys = s.box(1690, 460, 560, 120, "short keys → field names\ni → intent · p → programme · l → load_type · ls → its source\n"
                                     "t → temperature · r → spin_speed · …\nmissing fields take their defaults (null / UNSPECIFIED)", fill=WHITE, size=14)
    val = s.box(1690, 610, 560, 60, "contract validator → 40-field command, or {\"reject\": true}", fill=G_A, size=15)
    s.arrow(keys, val, side=("bottom", "top"))
    s.text(1695, 700, "How the student learned it (offline):", size=17, color=DARK)
    t1 = s.box(1690, 740, 560, 76, "Teacher: Qwen3-4B-Instruct fine-tuned on the washer schema\n96.1% exact match on the original suite", fill="#d0bfff", size=14)
    t2 = s.box(1690, 850, 560, 96, "Distillation on the teacher corpus (19,200 draws):\nlearn the teacher's answers (sequence-level KD)\n+ the teacher's token probabilities", fill="#e5dbff", size=14)
    t3 = s.box(1690, 980, 560, 96, "Paraphrase fine-tune: v10 TRAIN + 7,967 teacher-verified\nparaphrases, 2 epochs, next-token loss on the\ncommand only (prompt tokens masked)", fill=R_H, size=14)
    s.arrow(t1, t2, side=("bottom", "top"))
    s.arrow(t2, t3, side=("bottom", "top"))
    s.text(1695, 1100, "fresh team set after the gate (fine-tuned + constrained):\n65.4% exact · 34/39 rejections caught · 2 unsafe starts / 200", size=14, color=MUTED)

    s.box(40, 1370, 2240, 60, "19,702,528 parameters  ·  FP32 78.8 MB  ·  one forward pass per generated token  ·  "
                              "same tokenizer family as GPT-2  ·  not yet quantized or run on the ESP32-S3", fill=DARK, stroke=DARK, color=WHITE, size=18)

    for el in s.elements:  # hand-drawn look, as in model_pipeline.svg
        if el["type"] in ("rectangle", "ellipse", "diamond", "arrow"):
            el["roughness"] = 1
        if el["type"] == "text":
            el["fontFamily"] = 5
    s.save(HERE / "approach1_model_pipeline.excalidraw")


if __name__ == "__main__":
    architecture()
    model_pipeline()
    print("wrote approach1_architecture.excalidraw, approach1_model_pipeline.excalidraw")
