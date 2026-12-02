"""Generate the shared pipeline diagram (used by every approach), in the theme of the approach architecture diagrams.

    python generate_shared_pipeline.py
    npx -y @excalidraw/cli render shared_pipeline.excalidraw --out shared_pipeline.svg
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "approach2_bert_mini_v10" / "docs" / "diagrams"))
from excalidraw_lib import Scene  # noqa: E402

random.seed(5)

RED, RED_SOFT, PINK = "#c8102e", "#e8596e", "#f6c9d1"
DARK, GREY, MUTED = "#2b2f36", "#9aa0a6", "#5f6368"
GREEN, AMBER = "#2f9e44", "#f08c00"
BLUE, BLUE_SOFT = "#1971c2", "#dbe9fb"
WHITE = "#ffffff"


def main():
    s = Scene()
    s.text(40, 24, "Pipeline shared by every approach", size=34, color=DARK)
    s.text(40, 74, "The model only interprets · the decision layer decides what the machine may do · the controller executes",
           size=18, color=MUTED)
    for i, (fill, stroke, label) in enumerate([(RED, RED, "Neural model (one of the approaches)"),
                                               (DARK, DARK, "Deterministic code"),
                                               (GREEN, GREEN, "Accepted output"),
                                               (AMBER, AMBER, "Held / rejected (no actuation)")]):
        s.box(1640, 24 + i * 34, 26, 22, fill=fill, stroke=stroke, rounded=True)
        s.text(1678, 25 + i * 34, label, size=15, color=MUTED)

    y = 230
    req = s.box(40, y, 200, 130, "Request text\n\n\"wash the bedding\nat 60°C, 1200 rpm\"", fill=WHITE, stroke=DARK, size=16)
    tok = s.box(290, y, 210, 130, "Tokenizer\n\nWordPiece (Approach 2)\nBPE (Approach 1)", fill=DARK, stroke=DARK, color=WHITE, size=16)

    s.zone(550, y - 70, 380, 330, "MODEL  ·  one of the approaches", stroke=RED_SOFT, color=RED)
    a1 = s.box(575, y - 20, 330, 100, "Approach 1\nTinyStories student distilled from\na Qwen3-4B teacher · writes compact JSON", fill=RED, stroke=RED, color=WHITE, size=15)
    a2 = s.box(575, y + 100, 330, 100, "Approach 2\nBERT-mini encoder\n39 structured heads · INT8+INT16", fill=RED, stroke=RED, color=WHITE, size=15)

    cmd = s.box(980, y, 260, 130, "Canonical v10 command\n— or —\n{\"reject\": true}", fill=PINK, stroke=RED_SOFT, color=DARK, size=17)
    dec = s.box(1290, y - 10, 280, 150, "Decision layer\n\ndevice profile\nmachine state\nordered rules", fill=DARK, stroke=DARK, color=WHITE, size=17)
    ok = s.box(1630, y - 40, 250, 80, "ACCEPTED\nmotor / heater permission", fill=GREEN, stroke=GREEN, color=WHITE, size=16)
    hold = s.box(1630, y + 90, 250, 80, "HELD / REJECTED\nclarify · no actuation", fill=AMBER, stroke=AMBER, color=WHITE, size=16)
    mc = s.box(1630, y + 260, 250, 80, "Machine-specific command\n→ controller", fill=WHITE, stroke=DARK, size=16)

    s.arrow(req, tok)
    s.arrow(tok, a1, side=("right:0.3", "left"))
    s.arrow(tok, a2, side=("right:0.7", "left"))
    s.arrow(a1, cmd, side=("right", "left:0.3"))
    s.arrow(a2, cmd, side=("right", "left:0.7"))
    s.arrow(cmd, dec)
    s.arrow(dec, ok, side=("right:0.3", "left"))
    s.arrow(dec, hold, side=("right:0.75", "left"))
    s.arrow(ok, mc, side=("right", "right"), via=[(1920, y), (1920, y + 300)])

    # annotations under each stage
    ny = y + 300
    s.text(575, ny - 20, "interprets: intent, programme, load, soil,\ntemperature, spin, water, timings, options …", size=15, color=RED)
    sch = s.box(960, ny - 40, 300, 92, "schema/\n40 fields · allowed values · validator", fill=BLUE_SOFT, stroke=BLUE, color=BLUE, size=15)
    dl = s.box(1290, ny - 40, 280, 92, "decision_layer/\nnever adds a setting the model\ndid not produce", fill=BLUE_SOFT, stroke=BLUE, color=BLUE, size=14)
    s.arrow(sch, cmd, "defines", side=("top", "bottom"), color=BLUE, dashed=True, size=14)
    s.arrow(dl, dec, "implements", side=("top", "bottom"), color=BLUE, dashed=True, size=14)
    s.text(1290, ny + 70, "accepts · suppresses · holds · rejects", size=15, color=MUTED)

    s.box(40, ny + 120, 1880, 60, "Same command contract, same decision layer, same fresh test set  ·  only the model in the red box changes between approaches",
          fill=DARK, stroke=DARK, color=WHITE, size=19)
    s.save(HERE / "shared_pipeline.excalidraw")
    print("wrote shared_pipeline.excalidraw")


if __name__ == "__main__":
    main()
