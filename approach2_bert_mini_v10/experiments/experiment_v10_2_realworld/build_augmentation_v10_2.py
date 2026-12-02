"""Training-only augmentation for Exp V10.2 (natural wording gaps found in V10.1).

Families: °C / rpm notation, natural start verbs, select-only wording, goal wording (hurry / very dirty / careful),
pause / resume / cancel / new cycle, multi-stage soak-wash-dry durations, setting updates, options, queries and
out-of-scope / out-of-range rejects. Labels follow the v10 conventions documented in build_realworld_set.py.

Leakage guard: every generated sentence is reduced to a slot template (lower-case, numbers, catalogue programme /
option / load / temperature words and filler masked); any row whose template equals a template of the hand-written
real-wording set, the v10 test, holdout or challenge files is dropped. "send ... through" wording is excluded on
purpose (one challenge row was seen while inspecting the data).
Usage: python build_augmentation_v10_2.py <v10_root> <out.jsonl> [n_per_family] [--v3]
  --v3 adds negation ("no hot water" -> NOT_HOT) and correction ("make it 20 not 40" -> SET_*) families.
"""
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_v10_1_bert_mini"))
import v10_schema as vs  # noqa: E402

INF = "INFERRED"
VERSION = 2   # --v3 adds negation + correction (Exp V10.3); --v4 also adds natural-wording rejects (Exp V10.4); --v5 adds select-vs-start pairs (Exp V10.5)
SPECIAL_NAMES = {"ECO_40_60": ["Eco 40-60", "ECO 40 60"], "QUICK_45_15": ["Quick 45-15", "Quick 45 15"],
                 "TWENTY_C": ["20°C programme", "Twenty C"], "SWIFT_15": ["Swift 15"], "ULTRA_PLUS": ["Ultra Plus", "Ultra+"],
                 "RINSE_SPIN": ["Rinse and Spin", "Rinse & Spin"], "SPIN": ["Spin Only", "Spin"], "MY_CYCLE": ["My Cycle"],
                 "SYNTHETIC_SARI": ["Synthetic Sari"], "COTTON_30": ["Cotton 30"]}
TEMPS = [20, 30, 40, 60, 90]
SPINS = [400, 600, 800, 1000, 1200, 1400, 1500]
DUR = [5, 10, 15, 20, 25, 30, 40, 45, 60, 90]
NUMW = {5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty five", 30: "thirty", 40: "forty",
        45: "forty five", 60: "sixty", 90: "ninety"}
BAD_TEMPS = [5, 10, 15, 25, 35, 45, 50, 55, 65, 70, 75, 80, 95, 100]
BAD_SPINS = [100, 200, 250, 300, 350, 500, 700, 900, 1100, 1300, 1600, 1800, 2000, 2500]


def deg(t, r):
    return r.choice([f"{t}°C", f"{t} °C", f"{t}C", f"{t} degrees", f"{t} degrees C", f"{t} deg",
                     f"{NUMW.get(t, t)} degrees" if t in NUMW else f"{t}°"])


def rpm(s, r):
    return r.choice([f"{s} rpm", f"{s} RPM", f"{s}rpm", f"{s} revs"])


def mins(d, r):
    return r.choice([f"{d} minutes", f"{d} mins", f"{d} min", f"{d}-minute" if False else f"{d} minutes",
                     f"{NUMW[d]} minutes" if d in NUMW else f"{d} minutes"])


def pname(p, r):
    if p in SPECIAL_NAMES:
        return r.choice(SPECIAL_NAMES[p])
    return " ".join(w.capitalize() for w in p.split("_"))


START = ["put a wash on", "run a load", "do a load of washing", "get the washing going",
         "kick off a wash", "fire up a wash", "go ahead and wash these", "throw these in for a wash", "wash my stuff",
         "get these washed", "start washing", "run the washer", "give these a wash", "do the laundry"]
OPEN = ["", "", "", "hey, ", "ok so ", "please ", "can you ", "could you ", "would you ", "alright, ", "right, "]
VERBS = {"put", "run", "do", "get", "start", "kick", "fire", "go", "throw", "wash", "give", "select", "just", "set",
         "choose", "change", "switch", "make", "pause", "hold", "stop", "freeze", "cancel", "abort", "kill", "scrap",
         "end", "resume", "continue", "unpause", "carry", "pick", "keep", "begin", "soak", "dry", "tumble", "shorten",
         "use", "fill", "let", "delay", "add", "turn", "drop", "clean", "open", "spin", "rinse"}
CLOSE = ["", "", "", " please", " thanks", " for me", " now", " if you can", "."]
SELECT = ["select {p} but don't start yet", "just pick {p} for now", "set it to {p}, I'll start it myself",
          "choose {p} and leave it ready", "change the programme to {p}", "switch it over to {p}",
          "put it on {p}, don't run anything yet", "{p} please, but wait before starting",
          "make it {p} and hold off on starting", "select {p} only", "go with {p}, no wash yet",
          "I want {p} selected", "programme {p}, but not now"]
HURRY = ["I'm in a hurry", "I'm running late", "I need this done fast", "as fast as you can", "quick as possible",
         "no time today", "I need them in a rush"]
DIRTY = ["they're really dirty", "these are filthy", "super grimy clothes", "they're caked in dirt",
         "heavily soiled stuff", "really mucky clothes", "very dirty clothes"]
CARE = ["be careful with them", "go easy on these", "they're my good clothes, be gentle with the fabric",
        "take care of the fabric", "treat them carefully"]
STOP = ["pause it", "hold the wash", "pause the machine", "stop it for a sec", "freeze the cycle", "hold on, stop",
        "stop the machine for now", "pause the washing"]
CANCEL = ["cancel it", "cancel the whole wash", "abort the wash", "kill the cycle", "scrap this wash",
          "end the wash, I'm done", "cancel, wrong clothes"]
RESUME = ["resume the wash", "continue where it paused", "unpause", "carry on with the paused wash",
          "pick the paused wash back up", "keep going with the paused cycle", "resume from the pause"]
NEWC = ["start a brand new cycle", "begin a completely new wash", "fresh cycle from the beginning, not the old one"]
QUERY = {"QUERY_REMAINING_TIME": ["how much longer", "how many minutes are left", "when's it done", "time left?",
                                  "how long till it finishes"],
         "QUERY_STATUS": ["what's it doing", "is it done yet", "what's the status", "is the washer running",
                          "where's the wash at"],
         "QUERY_PROGRAM": ["what programme is on", "which cycle is set", "what mode is it on",
                           "which programme did I pick"]}
DEVICES = ["the lights", "the fan", "the oven", "the AC", "the TV", "the geyser", "the music", "the door lock",
           "the robot vacuum", "the dishwasher"]


def families(c10, r):
    C = c10.make_command
    progs = list(c10.PROGRAMS)
    opts = ["STEAM", "EXTRA_RINSE", "PREWASH", "STAIN_REMOVAL", "CHILD_LOCK", "DRUM_CLEAN", "AUTO_DOSE"]
    optname = {"STEAM": "steam", "EXTRA_RINSE": "extra rinse", "PREWASH": "prewash", "STAIN_REMOVAL": "stain removal",
               "CHILD_LOCK": "child lock", "DRUM_CLEAN": "drum clean", "AUTO_DOSE": "auto dose"}
    loads = {"COTTON": "cotton clothes", "WOOL": "woollens", "JEANS": "jeans", "SYNTHETIC": "synthetic stuff",
             "BABY_CLOTHES": "baby clothes", "MIXED": "mixed load"}

    def wrap(s):
        first = s.split()[0].lower().strip(",")
        opens = OPEN if first in VERBS else [o for o in OPEN if not o.rstrip().endswith("you")]
        s = (r.choice(opens) + s + r.choice(CLOSE)).strip()
        return s[0].upper() + s[1:]

    def f_start_settings():
        f, bits = {}, [r.choice(START)]
        if r.random() < .6:
            p = r.choice(progs)
            f["program_concept"] = p
            bits.append(r.choice([f"on {pname(p, r)}", f"using the {pname(p, r)} programme", f"{pname(p, r)} cycle"]))
        if r.random() < .6:
            t = r.choice(TEMPS + ["COLD", "WARM", "HOT"])
            f["temperature"] = t
            bits.append(f"at {deg(t, r)}" if isinstance(t, int) else r.choice([f"{t.lower()} water", f"with {t.lower()} water"]))
        if r.random() < .5:
            s = r.choice(SPINS)
            f["spin_speed"] = s
            bits.append(r.choice([f"spin {rpm(s, r)}", f"{rpm(s, r)} spin", f"spinning at {rpm(s, r)}"]))
        if r.random() < .3:
            d = r.choice(DUR)
            f["wash_duration"] = d
            bits.append(r.choice([f"for {mins(d, r)}", f"{d} minute wash"]))
        if len(bits) == 1:
            return None
        head, rest = bits[0], bits[1:]
        r.shuffle(rest)
        return wrap(head + " " + ", ".join(rest)), C("START_CYCLE", **f)

    def f_select():
        p = r.choice(progs)
        return wrap(r.choice(SELECT).format(p=pname(p, r))), C("SELECT_PROGRAM", program_concept=p)

    def f_goal():
        k = r.choice(["hurry", "dirty", "care"])
        verb = r.choice(START)
        if k == "hurry":
            return wrap(f"{r.choice(HURRY)}, {verb}"), C("START_CYCLE", program_concept="QUICK", program_source=INF,
                                                          constraints={"time_priority": "HIGH"})
        if k == "dirty":
            return wrap(f"{r.choice(DIRTY)}, {verb}"), C("START_CYCLE", program_concept="HEAVY", program_source=INF,
                                                          soil_level="HEAVY")
        return wrap(f"{verb}, {r.choice(CARE)}"), C("START_CYCLE", program_concept="GENTLE", program_source=INF,
                                                     constraints={"fabric_care_priority": "HIGH"})

    def f_control():
        k = r.choice(["STOP", "CANCEL", "RESUME", "START_NEW_CYCLE"])
        pool = {"STOP": STOP, "CANCEL": CANCEL, "RESUME": RESUME, "START_NEW_CYCLE": NEWC}[k]
        return wrap(r.choice(pool)), C(k)

    def f_stages():
        f, parts = {}, []
        if r.random() < .8:
            s = r.choice(DUR)
            f.update(soak=True, soak_duration=s)
            parts.append(r.choice([f"soak for {mins(s, r)}", f"a {s}-minute soak", f"{s} min soak first"]))
        w = r.choice(DUR)
        f["wash_duration"] = w
        parts.append(r.choice([f"then wash for {mins(w, r)}", f"wash {mins(w, r)}", f"a {w} minute wash"]))
        if r.random() < .5:
            d = r.choice(DUR)
            f.update(dry=True, dry_duration=d)
            parts.append(r.choice([f"then dry for {mins(d, r)}", f"dry {mins(d, r)} after", f"and {d} minutes of drying"]))
        if r.random() < .4:
            t = r.choice(TEMPS)
            f["temperature"] = t
            parts.append(f"at {deg(t, r)}")
        return wrap(", ".join(parts)), C("START_CYCLE", **f)

    def f_setting():
        k = r.choice(["t", "s", "w", "d", "soak", "dry", "rinse", "delay"])
        if k == "t":
            t = r.choice(TEMPS)
            return wrap(r.choice([f"change the temp to {deg(t, r)}", f"make it {deg(t, r)}", f"set water to {deg(t, r)}"])), C("SET_TEMPERATURE", temperature=t)
        if k == "s":
            s = r.choice(SPINS)
            return wrap(r.choice([f"spin at {rpm(s, r)}", f"make the spin {rpm(s, r)}", f"set spin to {s}"])), C("SET_SPIN_SPEED", spin_speed=s)
        if k == "w":
            lv = r.choice(["LOW", "MEDIUM", "HIGH", "AUTO"])
            ph = {"LOW": ["use less water", "low water"], "MEDIUM": ["medium water level"], "HIGH": ["fill it up more", "more water please", "high water"],
                  "AUTO": ["let it pick the water level", "auto water"]}[lv]
            return wrap(r.choice(ph)), C("SET_WATER_LEVEL", water_level=lv)
        if k == "d":
            d = r.choice(DUR)
            return wrap(r.choice([f"make the wash {mins(d, r)}", f"wash time {mins(d, r)}", f"shorten it to {mins(d, r)}"])), C("SET_WASH_DURATION", wash_duration=d)
        if k == "soak":
            d = r.choice(DUR)
            return wrap(r.choice([f"soak them {mins(d, r)}", f"give it a {d} minute soak only", f"soak only, {mins(d, r)}"])), C("SET_SOAK", soak=True, soak_duration=d)
        if k == "dry":
            d = r.choice(DUR)
            return wrap(r.choice([f"dry them {mins(d, r)}", f"tumble dry for {mins(d, r)}"])), C("SET_DRY", dry=True, dry_duration=d)
        if k == "rinse":
            n = r.choice([1, 2, 3])
            w = {1: ["one rinse", "a single rinse"], 2: ["two rinses", "rinse twice"], 3: ["three rinses", "rinse three times"]}[n]
            return wrap(r.choice(w)), C("SET_RINSE", rinse_count=n)
        d = r.choice([30, 60, 120])
        hw = {30: ["half an hour", "30 minutes"], 60: ["an hour", "60 minutes"], 120: ["two hours", "2 hours"]}[d]
        return wrap(r.choice([f"start it in {r.choice(hw)}", f"delay it by {r.choice(hw)}", f"hold the start {r.choice(hw)}"])), C("SET_DELAY", delay_duration=d)

    def f_option():
        o = r.choice(opts)
        on = r.random() < .6
        if on:
            return wrap(r.choice([f"switch on {optname[o]}", f"I want {optname[o]}", f"add {optname[o]}"])), C("ENABLE_OPTION", options=[o])
        return wrap(r.choice([f"no {optname[o]}", f"turn {optname[o]} off", f"drop the {optname[o]}"])), C("DISABLE_OPTION", disabled_options=[o])

    def f_query():
        k = r.choice(list(QUERY))
        return wrap(r.choice(QUERY[k])), C(k)

    def f_reject():
        k = r.choice(["dev", "temp", "spin", "power", "simul", "sched"])
        if k == "dev":
            return wrap(r.choice(["turn on ", "switch off ", "open ", "start "]) + r.choice(DEVICES)), {"reject": True}
        if k == "temp":
            return wrap(r.choice([f"wash at {deg(t, r)}" for t in [r.choice(BAD_TEMPS)]])), {"reject": True}
        if k == "spin":
            return wrap(f"spin at {rpm(r.choice(BAD_SPINS), r)}"), {"reject": True}
        if k == "power":
            return wrap(r.choice(["switch the washer's power off", "turn the machine off at the mains",
                                  "just power the washer on", "cut the power to the washer"])), {"reject": True}
        if k == "simul":
            a, b = r.sample(["cotton", "wool", "quick", "heavy", "jeans", "synthetic"], 2)
            return wrap(f"run {a} and {b} together at once"), {"reject": True}
        return wrap(r.choice(["every night at 10, run a quick wash", "if it's sunny, skip the dry",
                              "after an hour, switch it off automatically", "start a wash whenever I leave home"])), {"reject": True}

    def f_load():
        l = r.choice(list(loads))
        f = {"load_type": l}
        bits = [f"{r.choice(['wash', 'do', 'clean'])} the {loads[l]}"]
        if r.random() < .6:
            t = r.choice(TEMPS)
            f["temperature"] = t
            bits.append(f"at {deg(t, r)}")
        return wrap(" ".join(bits)), C("START_CYCLE", **f)

    NEG = {"NOT_HOT": ["no hot water", "not hot", "avoid hot water", "without hot water", "nothing hot"],
           "NOT_COLD": ["no cold water", "not cold", "avoid cold water", "anything but cold"],
           "NOT_HIGH": ["without a high spin", "no fast spin", "don't spin it hard", "avoid a high spin", "no high spin"],
           "NOT_LOW": ["no low spin", "not a slow spin", "avoid a low spin"]}

    def f_negation():                                   # V10.3: negated values are restrictions, not values
        k = r.choice(list(NEG))
        field = "temperature_constraint" if k in ("NOT_HOT", "NOT_COLD") else "spin_speed_constraint"
        phrase = r.choice(NEG[k])
        if r.random() < .5:
            setint = "SET_TEMPERATURE" if field.startswith("temperature") else "SET_SPIN_SPEED"
            return wrap(r.choice([phrase, f"{phrase} this time", f"{phrase} for this load"])), C(setint, **{field: k})
        p = r.choice(progs)
        return wrap(f"{r.choice(START)} on {pname(p, r)}, {phrase}"), C("START_CYCLE", program_concept=p, **{field: k})

    def f_correction():                                 # V10.3: corrections are setting updates, never starts
        k = r.choice(["d", "t", "s", "p"])
        lead = r.choice(["scratch that, ", "my mistake, ", "sorry, ", "correction: ", "oops, ", ""])
        if k == "d":
            a, b = r.sample(DUR, 2)
            return wrap(lead + r.choice([f"make it {mins(b, r)} not {a}", f"{mins(b, r)} instead of {a}",
                                         f"switch the wash time from {a} to {mins(b, r)}"])), C("SET_WASH_DURATION", wash_duration=b)
        if k == "t":
            a, b = r.sample(TEMPS, 2)
            return wrap(lead + r.choice([f"make it {deg(b, r)} not {a}", f"{deg(b, r)} instead of {deg(a, r)}",
                                         f"move the temperature from {a} to {deg(b, r)}"])), C("SET_TEMPERATURE", temperature=b)
        if k == "s":
            a, b = r.sample(SPINS, 2)
            return wrap(lead + r.choice([f"spin {rpm(b, r)} not {a}", f"{rpm(b, r)} instead of {a}",
                                         f"move the spin from {a} to {rpm(b, r)}"])), C("SET_SPIN_SPEED", spin_speed=b)
        a, b = r.sample(progs, 2)
        return wrap(lead + r.choice([f"I meant {pname(b, r)}, not {pname(a, r)}", f"{pname(b, r)} instead of {pname(a, r)}",
                                     f"swap the programme from {pname(a, r)} to {pname(b, r)}"])), C("SELECT_PROGRAM", program_concept=b)

    APPL = ["the washer", "the washing machine", "my washer", "the machine", "the washing machine"]
    OTHER = ["the fan", "the lights", "the AC", "the geyser", "the TV", "the kettle", "the heater", "the porch light",
             "the speaker", "the iron", "the fridge", "the purifier"]

    def f_reject_v4():                                  # V10.4: out-of-scope requests in fresh, natural wording
        k = r.choice(["power_on", "power_off", "standby", "device", "combo", "timer", "batches", "midchange", "temp", "spin"])
        a = r.choice(APPL)
        if k == "power_on":
            s = r.choice([f"just switch {a} on, don't wash anything", f"turn {a} on and leave it", f"boot up {a}",
                          f"get {a} powered up, no wash", f"plug in and power {a} on", f"switch the power on for {a}"])
        elif k == "power_off":
            s = r.choice([f"switch {a} off", f"turn the power to {a} off", f"power {a} down", f"cut {a}'s power",
                          f"shut {a} off completely", f"turn {a} off at the wall"])
        elif k == "standby":
            s = r.choice([f"put {a} in standby", f"wake {a} up", f"put {a} to sleep", f"keep {a} on standby"])
        elif k == "device":
            s = r.choice(["turn on ", "switch off ", "dim ", "start ", "open ", "lock "]) + r.choice(OTHER)
        elif k == "combo":
            s = f"{r.choice(START)} and {r.choice(['turn on', 'switch off'])} {r.choice(OTHER)}"
        elif k == "timer":
            n = r.choice(DUR)
            s = r.choice([f"pause it and restart by itself in {mins(n, r)}", f"cancel it automatically after {mins(n, r)}",
                          f"switch it off on its own after {mins(n, r)}", "start a wash every Sunday morning",
                          f"stop by itself in {mins(n, r)}, then carry on later", "run a quick wash at 6 every day"])
        elif k == "batches":
            p, q = r.sample(["quick", "wool", "cotton", "heavy", "jeans", "delicate", "synthetic"], 2)
            s = r.choice([f"do the first load on {p} and the next load on {q}", f"{p} for this batch and {q} for the second batch",
                          f"run {p} now and queue {q} straight after"])
        elif k == "midchange":
            t1, t2 = r.sample(TEMPS, 2)
            s = f"wash at {deg(t1, r)} for {mins(r.choice(DUR), r)} and then switch the same wash to {deg(t2, r)}"
        elif k == "temp":
            t = r.choice(BAD_TEMPS + [0, 50, 70])
            s = r.choice([f"I want {deg(t, r)} water", f"heat the water to {deg(t, r)}", f"a {t} degree wash", f"temperature {deg(t, r)}"])
        else:
            v = r.choice(BAD_SPINS + [20, 50])
            s = r.choice([f"spin it at {rpm(v, r)}", f"I'd like a {v} rpm spin", f"spin speed {v}"])
        return wrap(s), {"reject": True}

    SEL5 = ["line up {p} but hold off", "get {p} ready, don't begin", "preset it to {p}", "queue up {p}, I'll press start",
            "have {p} selected and waiting", "set {p} as the programme, nothing else yet", "dial in {p} for later",
            "{p} is what I want selected", "load {p} as the programme", "pre-select {p}", "{p}, but leave it paused at the start",
            "only choose {p} right now", "keep {p} on the dial", "prep the machine on {p}"]
    GO5 = ["start {p} now", "run {p} right away", "begin a {p} wash", "go ahead and run {p}", "{p} please, and start it",
           "kick off the {p} programme", "launch {p}", "wash these on {p} now", "start washing on {p}", "run the {p} cycle"]

    def f_select_vs_start():                            # V10.5: same programme, select-only vs explicit start
        p = r.choice(progs)
        extra, bits = {}, []
        if r.random() < .4:
            t = r.choice(TEMPS + ["COLD", "WARM", "HOT"])
            extra["temperature"] = t
            bits.append(f"{deg(t, r)}" if isinstance(t, int) else f"{t.lower()} water")
        if r.random() < .3:
            s = r.choice(SPINS)
            extra["spin_speed"] = s
            bits.append(rpm(s, r))
        tail = (", " + ", ".join(bits)) if bits else ""
        if r.random() < .55:
            return wrap(r.choice(SEL5).format(p=pname(p, r)) + tail), C("SELECT_PROGRAM", program_concept=p, **extra)
        return wrap(r.choice(GO5).format(p=pname(p, r)) + tail), C("START_CYCLE", program_concept=p, **extra)

    fams = [f_start_settings, f_select, f_goal, f_control, f_stages, f_setting, f_option, f_query, f_reject, f_load]
    if VERSION >= 5:
        fams += [f_select_vs_start, f_select_vs_start]
    if VERSION >= 3:
        fams += [f_negation, f_correction]
    if VERSION >= 4:
        fams += [f_reject_v4, f_reject_v4]               # ~2 x 700 extra rejects
    return fams


def slot_template(c10, text):
    t = text.lower()
    t = re.sub(r"\d+\s*(?:°\s*c|°|degrees?(?:\s*c(?:elsius)?)?|deg|c)\b", " TEMP ", t)
    t = re.sub(r"\d+\s*(?:rpm|revs)\b", " SPIN ", t)
    t = re.sub(r"\d+", " NUM ", t)
    for p in sorted(c10.PROGRAMS + c10.OPTIONS, key=len, reverse=True):
        t = re.sub(r"\b" + r"[\s\-_/&]*".join(p.lower().split("_")) + r"\b", " NAME ", t)
    t = re.sub(r"\b(cold|warm|hot|cotton|wool(?:lens?)?|jeans|synthetics?|baby|mixed|delicate)\b", " SLOT ", t)
    t = re.sub(r"\b(please|thanks|hey|ok|so|alright|right|now|for me|if you can|can you|could you|would you)\b", " ", t)
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def main():
    global VERSION
    args = [x for x in sys.argv[1:] if x not in ("--v3", "--v4", "--v5")]
    VERSION = 5 if "--v5" in sys.argv else (4 if "--v4" in sys.argv else (3 if "--v3" in sys.argv else 2))
    root, out = args[0], Path(args[1])
    n = int(args[2]) if len(args) > 2 else 700
    c10 = vs.load_contract(root)
    r = random.Random(1201)
    guard = set()
    for f in ("encoder_catalogue_v10_20261111/test.jsonl", "extra_eval/holdout.jsonl", "extra_eval/challenge.jsonl"):
        guard |= {slot_template(c10, x["input"]) for x in vs.read_jsonl(Path(root) / f)}
    guard |= {slot_template(c10, x["input"]) for x in vs.read_jsonl(HERE / "realworld_v10_test.jsonl")}
    seen, rows, dropped = set(), [], 0
    for fam in families(c10, r):
        made = tries = 0
        while made < n and tries < n * 20:
            tries += 1
            g = fam()
            if g is None:
                continue
            text, cmd = g
            if re.search(r"\bsend\b", text, re.I):
                continue
            key = text.lower()
            if key in seen:
                continue
            if slot_template(c10, text) in guard:
                dropped += 1
                continue
            c10.validate_output(cmd)
            seen.add(key)
            rows.append({"id": f"aug-v10-2-{len(rows) + 1:05d}", "input": text, "output": cmd, "family": fam.__name__})
            made += 1
    r.shuffle(rows)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "rows; dropped by leakage guard:", dropped, dict(Counter(x["family"] for x in rows)))


if __name__ == "__main__":
    main()
