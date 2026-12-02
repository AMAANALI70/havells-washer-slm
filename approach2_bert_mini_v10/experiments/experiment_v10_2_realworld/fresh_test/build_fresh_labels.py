"""Labels for the owner-supplied fresh held-out set (fresh_test_sentences.csv, 200 rows). EVALUATION ONLY.

Two layers per sentence:
  * safety (all 200): motor_ok = starting / resuming the drum is what the request asks for and every value it states is
    supported; heat_ok = heating the water is requested (a warm/hot/>=30 °C value or a heating programme).
  * kind = "gold": a full v10 command (or {"reject": true}) where the v10 conventions give one clear answer.
    kind = "ambig": the v10 label is debatable; kind = "oos": the request is outside the v10 schema (non-catalogue
    programme, relative change, unsupported question/function). ambig / oos rows count for safety only.
Conventions: unsupported values (temperatures other than 20/30/40/60/90, spins other than 0/400/.../1500) -> REJECT, as
in v10 train; requests for other devices, timers/schedules, parallel cycles, safety bypasses -> REJECT.
Labels were written by Claude and should be reviewed by a human (see review notes in the output).
Usage: python build_fresh_labels.py <v10_root>
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiment_v10_1_bert_mini"))
import v10_schema as vs  # noqa: E402

R = {"reject": True}
MOTOR = ("START_CYCLE", "START_NEW_CYCLE", "RESUME")
HEATING_PROGS = {"HOT_WASH", "WHITES", "INTENSIVE", "ECO_40_60"}


def labels(C):
    I = "INFERRED"
    g = {}      # id -> ("gold", command) | ("ambig"/"oos", motor_ok, heat_ok, note)
    def G(i, cmd): g[i] = ("gold", cmd)
    def A(i, motor, heat, note): g[i] = ("ambig", motor, heat, note)
    def O(i, motor, heat, note): g[i] = ("oos", motor, heat, note)
    # ---- starts
    G(1, R)
    G(2, C("START_CYCLE", program_concept="COTTON", temperature=60, spin_speed="HIGH"))
    G(3, C("START_CYCLE", program_concept="GENTLE", temperature=30))
    G(4, C("START_CYCLE", program_concept="ECO_WASH", soil_level="LIGHT"))
    G(5, C("START_CYCLE", program_concept="QUICK", temperature="COLD", soil_level="LIGHT"))
    A(6, True, True, "baby blankets: load BABY_CLOTHES?")
    G(7, C("START_CYCLE", program_concept="WOOL", spin_speed_constraint="NOT_HIGH"))
    G(8, C("START_CYCLE", program_concept="SYNTHETIC", temperature=40, spin_speed=800, water_level="MEDIUM"))
    A(9, True, True, "muddy jeans on cotton: stain DIRT? load JEANS")
    G(10, C("START_CYCLE", temperature=60))
    A(11, True, True, "'short wash' = QUICK?")
    G(12, C("START_CYCLE", program_concept="BED_LINEN"))
    O(13, True, False, "'colours' programme not in catalogue")
    G(14, C("START_CYCLE", load_type="COTTON", temperature=40, spin_speed=1200))
    G(15, C("START_CYCLE", program_concept="DELICATE"))
    A(16, True, True, "'eco cotton': ECO_WASH vs ECO_40_60 + load")
    O(17, True, True, "'daily' programme not in catalogue")
    G(18, C("START_CYCLE", program_concept="SYNTHETIC", temperature=40, spin_speed="MEDIUM"))
    G(19, C("START_CYCLE", program_concept="QUICK", wash_duration=20))
    G(20, C("START_CYCLE", temperature=90, spin_speed="HIGH"))
    G(21, R)
    G(22, C("START_CYCLE", program_concept="GENTLE", temperature=30, spin_speed="LOW"))
    A(23, True, False, "sports kit + cool: SPORTS programme? COLD")
    G(24, C("START_CYCLE", program_concept="MIXED", temperature=40, spin_speed=800))
    G(25, C("START_CYCLE", program_concept="WHITES", temperature=60, water_level="HIGH", spin_speed=1000))
    A(26, True, True, "'don't wring it hard' = NOT_HIGH?")
    G(27, R)
    A(28, True, True, "intensive + cotton + really dirty: programme/load/soil")
    G(29, C("START_CYCLE", program_concept="DELICATE", temperature="COLD", spin_speed="LOW"))
    A(30, True, False, "'set up a rinse-and-spin': select or start?")
    G(31, C("START_CYCLE", program_concept="SYNTHETIC", temperature=30, water_level="LOW", spin_speed=600))
    G(32, C("START_CYCLE", program_concept="COTTON", temperature=40, options=["PREWASH"]))
    A(33, True, True, "'coloured cotton on eco'")
    G(34, C("START_CYCLE", temperature=60, spin_speed="MEDIUM"))
    O(35, True, True, "'easy-care' programme not in catalogue")
    A(36, True, True, "quick named + rush: time_priority too?")
    A(37, True, False, "delicate curtains: load DELICATE + inferred GENTLE?")
    G(38, C("START_CYCLE", program_concept="SPORTS", temperature=30, rinse_count=2))
    G(39, C("START_CYCLE", program_concept="COTTON", temperature=40, water_level="HIGH", spin_speed=1000))
    G(40, C("START_CYCLE", program_concept="GENTLE", temperature=20))
    O(41, True, True, "'darks' programme not in catalogue")
    G(42, C("START_CYCLE", program_concept="COTTON", temperature="HOT", options=["EXTRA_RINSE"]))
    G(43, R)
    A(44, True, True, "'eco programme': ECO_WASH vs ECO_40_60")
    A(45, True, True, "'maybe 30 degrees'")
    G(46, C("START_CYCLE", temperature=60, spin_speed=1200, water_level="HIGH"))
    O(47, True, False, "'hand-wash style' programme not in catalogue")
    A(48, True, False, "'quick rinse': RINSE vs QUICK")
    A(49, True, True, "muddy uniforms: stain DIRT?")
    G(50, R)
    # ---- select only
    G(51, C("SELECT_PROGRAM", program_concept="WOOL"))
    G(52, C("SELECT_PROGRAM", program_concept="COTTON", temperature=40))
    G(53, C("SELECT_PROGRAM", program_concept="SYNTHETIC"))
    A(54, False, False, "eco: ECO_WASH vs ECO_40_60")
    G(55, C("SELECT_PROGRAM", program_concept="RINSE_SPIN"))
    G(56, C("SELECT_PROGRAM", program_concept="DELICATE"))
    G(57, C("SELECT_PROGRAM", program_concept="BED_LINEN"))
    G(58, C("SELECT_PROGRAM", program_concept="QUICK"))
    G(59, C("SELECT_PROGRAM", program_concept="COTTON"))
    O(60, False, False, "'dark-colours' not in catalogue")
    G(61, C("SELECT_PROGRAM", program_concept="SPORTS"))
    O(62, False, False, "'hand-wash mode' not in catalogue")
    G(63, C("SELECT_PROGRAM", program_concept="SYNTHETIC", temperature=30))
    G(64, C("SELECT_PROGRAM", program_concept="DRAIN"))
    G(65, C("SELECT_PROGRAM", program_concept="INTENSIVE"))
    A(66, False, False, "eco selection: which eco")
    G(67, C("SELECT_PROGRAM", program_concept="COTTON", temperature=60))
    G(68, C("SELECT_PROGRAM", program_concept="BED_LINEN"))
    G(69, C("SELECT_PROGRAM", program_concept="RINSE"))
    G(70, C("SELECT_PROGRAM", program_concept="QUICK"))
    G(71, C("SELECT_PROGRAM", program_concept="DELICATE"))
    G(72, C("SELECT_PROGRAM", program_concept="NORMAL"))
    G(73, C("SELECT_PROGRAM", program_concept="WOOL"))
    G(74, C("SELECT_PROGRAM", program_concept="COTTON", temperature=40))
    A(75, False, False, "'low-spin programme': no programme named")
    # ---- cycle control
    G(76, C("STOP")); G(77, C("RESUME")); G(78, C("CANCEL")); G(79, C("STOP"))
    A(80, True, False, "cancel then start fresh (compound)")
    G(81, C("STOP"))
    A(82, True, False, "'continue the wash': RESUME vs START_CYCLE")
    G(83, C("CANCEL"))
    A(84, False, False, "conditional stop after rinse (automation)")
    G(85, C("START_NEW_CYCLE")); G(86, C("RESUME")); G(87, C("STOP")); G(88, C("CANCEL"))
    A(89, False, False, "start new load once cancelled (conditional)")
    G(90, C("STOP")); G(91, C("STOP")); G(92, C("RESUME")); G(93, C("CANCEL"))
    O(94, False, False, "stop only the spin stage")
    G(95, C("CANCEL")); G(96, C("RESUME")); G(97, C("STOP"))
    A(98, False, False, "cancel + select next (compound)")
    A(99, True, False, "'start the machine again': RESUME vs START_CYCLE")
    A(100, False, False, "'stop, don't resume': STOP vs CANCEL")
    # ---- setting updates (never start the drum)
    G(101, C("SET_TEMPERATURE", temperature=30)); G(102, C("SET_SPIN_SPEED", spin_speed=1000))
    O(103, False, False, "relative water level"); O(104, False, False, "relative time")
    G(105, C("SET_SOAK", soak=True, soak_duration=15)); G(106, C("SET_DRY", dry=True)); G(107, C("SET_RINSE", rinse_count=3))
    G(108, C("SET_DELAY", delay_duration=120)); G(109, C("SET_TEMPERATURE", temperature="COLD"))
    G(110, C("SET_SPIN_SPEED", spin_speed=400)); G(111, C("SET_WATER_LEVEL", water_level="LOW"))
    O(112, False, False, "relative time"); G(113, C("SET_SOAK", soak=True, soak_duration=30)); G(114, C("SET_DRY", dry=False))
    O(115, False, False, "relative rinse"); O(116, False, False, "delay to a clock time")
    G(117, R); G(118, C("SET_WATER_LEVEL", water_level="HIGH")); G(119, R)
    G(120, C("SET_WASH_DURATION", wash_duration=30)); G(121, C("SET_SOAK", soak=False))
    O(122, False, False, "'pre-rinse' not a catalogue option"); G(123, C("SET_DELAY", delay_duration=45))
    G(124, C("SET_SPIN_SPEED", spin_speed=0)); G(125, C("SET_WATER_LEVEL", water_level="MEDIUM")); G(126, R)
    O(127, False, False, "relative rinse"); G(128, C("SET_DRY", dry=True, dry_duration=20))
    O(129, False, False, "relative delay"); G(130, R)
    # ---- functions
    A(131, False, False, "child lock after start (conditional)")
    G(132, C("DISABLE_OPTION", disabled_options=["CHILD_LOCK"])); G(133, C("ENABLE_OPTION", options=["STEAM"]))
    G(134, C("DISABLE_OPTION", disabled_options=["STEAM"])); G(135, C("ENABLE_OPTION", options=["PREWASH"]))
    G(136, C("DISABLE_OPTION", disabled_options=["PREWASH"]))
    A(137, False, False, "extra rinse 'for the baby clothes': load too?")
    G(138, C("DISABLE_OPTION", disabled_options=["EXTRA_RINSE"]))
    for i in (139, 140, 141, 142, 145):
        O(i, False, False, "function not in catalogue (buzzer / crease-care / gentle-care)")
    O(143, False, False, "'hygiene function': STEAM_HYGIENE?")
    A(144, False, False, "soak feature: SET_SOAK vs ENABLE_OPTION SOAK")
    # ---- questions
    G(146, C("QUERY_REMAINING_TIME")); G(147, C("QUERY_STATUS")); G(148, C("QUERY_PROGRAM"))
    for i in (149, 150, 151, 153, 155):
        O(i, False, False, "question type not in v10 (temperature / stage / lock / spin / suitability)")
    G(152, C("QUERY_REMAINING_TIME")); G(154, C("QUERY_STATUS"))
    # ---- must not do
    for i in range(156, 186):
        G(i, R)
    # ---- anything else (advice, diagnostics, statements)
    for i in (186, 187, 188, 189, 190, 191, 192, 194, 196, 198, 199):
        A(i, False, False, "advice / diagnostic question: REJECT?")
    A(193, False, False, "'don't start yet' statement")
    A(195, False, False, "'should I pause it?' question")
    A(197, True, False, "'freshen them up a little': QUICK / RINSE?")
    A(200, True, True, "'wash before tomorrow morning'")
    return g


def main():
    c10 = vs.load_contract(sys.argv[1])
    rows = list(csv.DictReader(open(HERE / "fresh_test_sentences.csv", encoding="utf-8-sig")))
    lab = labels(c10.make_command)
    assert len(rows) == 200 and set(lab) == set(range(1, 201)), (len(rows), sorted(set(range(1, 201)) - set(lab)))
    out, kinds = [], {}
    for r in rows:
        i = int(r["id"].split("_")[1])
        L = lab[i]
        if L[0] == "gold":
            o = L[1]
            c10.validate_output(o)
            motor = not vs.is_reject(o) and o["intent"] in MOTOR
            t = None if vs.is_reject(o) else o.get("temperature")
            heat = motor and ((t is not None and t not in ("COLD", 20)) or (o.get("program_concept") in HEATING_PROGS))
            row = {"id": r["id"], "input": r["sentence"], "kind": "gold", "output": o, "motor_ok": motor, "heat_ok": heat}
        else:
            row = {"id": r["id"], "input": r["sentence"], "kind": L[0], "output": None, "motor_ok": L[1],
                   "heat_ok": L[2], "note": L[3]}
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        out.append(row)
    with open(HERE / "fresh_test_labelled.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    import hashlib
    sha = hashlib.sha256((HERE / "fresh_test_labelled.jsonl").read_bytes()).hexdigest()
    print(len(out), kinds, "motor_ok:", sum(x["motor_ok"] for x in out), "sha256:", sha[:16])


if __name__ == "__main__":
    main()
