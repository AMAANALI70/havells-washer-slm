"""Tiny helper for building clean Excalidraw scenes programmatically.

Shapes get centred, pre-wrapped bound text; arrows bind to shapes so the diagram stays editable
on excalidraw.com. Render with:  npx @excalidraw/cli render <file>.excalidraw --out <file>.svg
"""
import json
import random

FONT = 6          # Nunito (embedded in SVG output)
CHAR_W = 0.56     # approximate glyph width / font size for Nunito
LINE_H = 1.25


def _base(kind, x, y, w, h, **kw):
    el = {
        "id": kw.pop("id"), "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
        "strokeColor": kw.pop("stroke", "#1e1e1e"), "backgroundColor": kw.pop("fill", "transparent"),
        "fillStyle": "solid", "strokeWidth": kw.pop("stroke_width", 2), "strokeStyle": kw.pop("stroke_style", "solid"),
        "roughness": 0, "opacity": kw.pop("opacity", 100), "groupIds": [], "frameId": None,
        "roundness": kw.pop("roundness", {"type": 3}), "seed": random.randint(1, 2**31 - 1), "version": 1,
        "versionNonce": random.randint(1, 2**31 - 1), "isDeleted": False, "boundElements": [],
        "updated": 1, "link": None, "locked": False,
    }
    el.update(kw)
    return el


class Scene:
    def __init__(self):
        self.elements = []
        self._n = 0
        self.by_id = {}

    def _id(self, prefix):
        self._n += 1
        return f"{prefix}{self._n}"

    def _add(self, el):
        self.elements.append(el)
        self.by_id[el["id"]] = el
        return el

    def text(self, x, y, txt, size=18, color="#1e1e1e", align="left", w=None, container=None, bold=False, font=FONT):
        lines = txt.split("\n")
        tw = w if w is not None else max(len(l) for l in lines) * size * CHAR_W
        th = len(lines) * size * LINE_H
        el = _base("text", x, y, tw, th, id=self._id("t"), stroke=color, roundness=None,
                   text=txt, originalText=txt, fontSize=size, fontFamily=font, textAlign=align,
                   verticalAlign="middle" if container else "top", containerId=container,
                   lineHeight=LINE_H, autoResize=True)
        return self._add(el)

    def box(self, x, y, w, h, label="", fill="#ffffff", stroke="#1e1e1e", color="#1e1e1e", size=18,
            shape="rectangle", stroke_style="solid", stroke_width=2, rounded=True, label_valign="middle"):
        el = _base(shape, x, y, w, h, id=self._id("b"), fill=fill, stroke=stroke, stroke_style=stroke_style,
                   stroke_width=stroke_width, roundness={"type": 3} if rounded and shape == "rectangle" else (
                       {"type": 2} if shape != "rectangle" else None))
        self._add(el)
        if label:
            lines = label.split("\n")
            th = len(lines) * size * LINE_H
            tw = w - 16
            ty = y + (h - th) / 2 if label_valign == "middle" else y + 10
            t = self.text(x + 8, ty, label, size=size, color=color, align="center", w=tw, container=el["id"])
            if label_valign == "top":
                t["verticalAlign"] = "top"
            el["boundElements"].append({"id": t["id"], "type": "text"})
        return el

    def zone(self, x, y, w, h, title, stroke="#9aa0a6", fill="transparent", color="#5f6368", size=16,
             title_pos="top"):
        """Dashed grouping rectangle with a caption in its top-left (or bottom-left) corner."""
        z = _base("rectangle", x, y, w, h, id=self._id("z"), fill=fill, stroke=stroke, stroke_style="dashed",
                  stroke_width=2, roundness={"type": 3})
        self._add(z)
        ty = y + 10 if title_pos == "top" else y + h - size * LINE_H - 10
        self.text(x + 16, ty, title, size=size, color=color)
        return z

    def arrow(self, a, b, label="", color="#495057", side=("right", "left"), dashed=False, size=14,
              via=None, start_head=None, end_head="arrow"):
        """Arrow from shape a to shape b. side = exit side of a, entry side of b. via = intermediate abs points."""
        def anchor(el, s):
            # side may carry a fraction along the edge, e.g. "top:0.25" or "right:0.7"
            s, _, frac = s.partition(":")
            f = float(frac) if frac else 0.5
            x, y, w, h = el["x"], el["y"], el["width"], el["height"]
            return {"right": (x + w, y + h * f), "left": (x, y + h * f),
                    "top": (x + w * f, y), "bottom": (x + w * f, y + h)}[s]
        sx, sy = anchor(a, side[0])
        ex, ey = anchor(b, side[1])
        gap = 6
        def nudge(px, py, s, sign):
            d = {"right": (gap, 0), "left": (-gap, 0), "top": (0, -gap), "bottom": (0, gap)}[s.partition(":")[0]]
            return px + sign * d[0], py + sign * d[1]
        sx, sy = nudge(sx, sy, side[0], 1)
        ex, ey = nudge(ex, ey, side[1], 1)
        pts = [(sx, sy)] + list(via or []) + [(ex, ey)]
        rel = [[px - sx, py - sy] for px, py in pts]
        xs = [p[0] for p in rel]
        ys = [p[1] for p in rel]
        ar = _base("arrow", sx, sy, max(xs) - min(xs), max(ys) - min(ys), id=self._id("a"), stroke=color,
                   stroke_style="dashed" if dashed else "solid", stroke_width=2, roundness=None,
                   points=rel, lastCommittedPoint=None,
                   startBinding={"elementId": a["id"], "focus": 0, "gap": gap},
                   endBinding={"elementId": b["id"], "focus": 0, "gap": gap},
                   startArrowhead=start_head, endArrowhead=end_head, elbowed=False)
        self._add(ar)
        a["boundElements"].append({"id": ar["id"], "type": "arrow"})
        b["boundElements"].append({"id": ar["id"], "type": "arrow"})
        if label:
            mid = len(pts) // 2
            if len(pts) % 2 == 0:
                mx = (pts[mid - 1][0] + pts[mid][0]) / 2
                my = (pts[mid - 1][1] + pts[mid][1]) / 2
            else:
                mx, my = pts[mid]
            lines = label.split("\n")
            tw = max(len(l) for l in lines) * size * CHAR_W
            th = len(lines) * size * LINE_H
            t = self.text(mx - tw / 2, my - th / 2, label, size=size, color=color, align="center", w=tw,
                          container=ar["id"])
            ar["boundElements"].append({"id": t["id"], "type": "text"})
        return ar

    def save(self, path, background="#ffffff"):
        doc = {"type": "excalidraw", "version": 2, "source": "https://github.com/AMAANALI70/SLM",
               "elements": self.elements,
               "appState": {"viewBackgroundColor": background, "gridSize": None}, "files": {}}
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
