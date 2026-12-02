"""Hand-written, hand-labelled real-wording evaluation set in the v10 schema (EVALUATION ONLY — never train on it).

Every sentence was written by hand to sound like a person talking to a washer (contractions, °C, rpm, filler,
indirect requests), and every label was assigned by hand following the v10 field guide and the conventions
observed in v10 train:
  * a named programme -> program_source USER; a goal-derived one -> INFERRED and only GENTLE (care / delicate load),
    HEAVY (heavily soiled) or QUICK (hurry / time goal); time / care / cleaning goals also set the constraint
  * "woollen / delicate clothes" -> load_type + inferred GENTLE (field guide); "very dirty / heavily soiled" ->
    soil HEAVY + inferred HEAVY + cleaning priority only when cleaning is asked for
  * pause / hold -> STOP; cancel / end / abort -> CANCEL; continue the *paused / unfinished* wash -> RESUME;
    an explicit fresh cycle -> START_NEW_CYCLE; plain "start / run / wash" -> START_CYCLE
  * a standalone soak / dry / rinse / delay / temperature / spin / water setting -> the matching SET_* intent;
    selecting a programme without starting -> SELECT_PROGRAM
  * requests the washer cannot do (other devices, electrical power on/off, values outside the catalogue,
    simultaneous / conditional / scheduled automation) -> {"reject": true}
Usage: python build_realworld_set.py <v10_root>   -> writes realworld_v10_test.jsonl next to this file
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_v10_1_bert_mini"))
import v10_schema as vs  # noqa: E402

R = {"reject": True}


def build(c10):
    def C(intent, **f):
        return c10.make_command(intent, **f)
    inf = "INFERRED"
    rows = [
        # ---------------- A. start with explicit programme / settings (natural wording, °C, rpm)
        ("A", "Hey, start the washing machine and get these clothes washed.", C("START_CYCLE")),
        ("A", "Can you put a load of washing on?", C("START_CYCLE")),
        ("A", "Wash these clothes for 20 minutes on a quick cycle.", C("START_CYCLE", program_concept="QUICK", wash_duration=20)),
        ("A", "Run the cotton programme at 40°C please.", C("START_CYCLE", program_concept="COTTON", temperature=40)),
        ("A", "Put the jeans programme on with cold water.", C("START_CYCLE", program_concept="JEANS", temperature="COLD")),
        ("A", "Start a normal wash at 40°C with a spin of 1000 rpm.", C("START_CYCLE", program_concept="NORMAL", temperature=40, spin_speed=1000)),
        ("A", "Set the spin speed to 800 RPM and wash these clothes in cold water.", C("START_CYCLE", temperature="COLD", spin_speed=800)),
        ("A", "Wash my cotton clothes at 60°C.", C("START_CYCLE", load_type="COTTON", temperature=60)),
        ("A", "Do a synthetic wash, 30 degrees, 600 rpm.", C("START_CYCLE", program_concept="SYNTHETIC", temperature=30, spin_speed=600)),
        ("A", "Could you run the wool cycle for my sweaters?", C("START_CYCLE", program_concept="WOOL", load_type="WOOL")),
        ("A", "Kick off a mixed wash for 45 minutes.", C("START_CYCLE", program_concept="MIXED", wash_duration=45)),
        ("A", "Go ahead and wash the baby clothes on the baby care programme.", C("START_CYCLE", program_concept="BABY_CARE", load_type="BABY_CLOTHES")),
        ("A", "Fire up the Eco 40-60 programme.", C("START_CYCLE", program_concept="ECO_40_60")),
        ("A", "Start the hot wash programme.", C("START_CYCLE", program_concept="HOT_WASH")),
        ("A", "Run Steam Treat on these shirts.", C("START_CYCLE", program_concept="STEAM_TREAT")),
        ("A", "Use the Wrinkle Free programme and spin at 400 rpm.", C("START_CYCLE", program_concept="WRINKLE_FREE", spin_speed=400)),
        ("A", "Wash the bedsheets on bed linen, 60°C.", C("START_CYCLE", program_concept="BED_LINEN", temperature=60)),
        ("A", "Start a quick wash, 30 minutes, warm water.", C("START_CYCLE", program_concept="QUICK", wash_duration=30, temperature="WARM")),
        ("A", "Please wash everything at 90°C on the cotton programme.", C("START_CYCLE", program_concept="COTTON", temperature=90)),
        ("A", "Spin at 1400 rpm and run a cotton wash.", C("START_CYCLE", program_concept="COTTON", spin_speed=1400)),
        ("A", "Do the delicate cycle with a low spin.", C("START_CYCLE", program_concept="DELICATE", spin_speed="LOW")),
        ("A", "Wash these at 20°C, 15 minutes.", C("START_CYCLE", temperature=20, wash_duration=15)),
        ("A", "Run a heavy wash with hot water.", C("START_CYCLE", program_concept="HEAVY", temperature="HOT")),
        ("A", "Wash the towels with three rinses.", C("START_CYCLE", rinse_count=3)),
        ("A", "Wash my clothes and give them an extra rinse.", C("START_CYCLE", options=["EXTRA_RINSE"])),
        ("A", "Start a wash with the child lock on.", C("START_CYCLE", options=["CHILD_LOCK"])),
        ("A", "Wash my synthetics with a medium spin.", C("START_CYCLE", load_type="SYNTHETIC", spin_speed="MEDIUM")),
        ("A", "Run a normal wash and use a high water level.", C("START_CYCLE", program_concept="NORMAL", water_level="HIGH")),
        ("A", "Wash the jeans, no spinning please.", C("START_CYCLE", load_type="JEANS", spin_speed=0)),
        ("A", "Run a 60 minute cotton wash at 40°C, 1200 rpm.", C("START_CYCLE", program_concept="COTTON", wash_duration=60, temperature=40, spin_speed=1200)),
        ("A", "Wash these clothes with steam.", C("START_CYCLE", options=["STEAM"])),
        ("A", "Do a sports programme wash please.", C("START_CYCLE", program_concept="SPORTS")),
        ("A", "Wash these with prewash and stain removal.", C("START_CYCLE", options=["PREWASH", "STAIN_REMOVAL"])),
        ("A", "Start a 25 minute wash.", C("START_CYCLE", wash_duration=25)),
        ("A", "Wash the whites on the whites programme at 60°C.", C("START_CYCLE", program_concept="WHITES", temperature=60)),
        ("A", "Wash the clothes, they've got oil stains.", C("START_CYCLE", stain_type="OIL")),
        ("A", "There are food stains on these, wash them please.", C("START_CYCLE", stain_type="FOOD")),
        ("A", "Wash the gym clothes, they're sweaty.", C("START_CYCLE", stain_type="SWEAT")),
        ("A", "Wash these at warm temperature and dry them afterwards.", C("START_CYCLE", temperature="WARM", dry=True)),
        ("A", "Wash my clothes but don't dry them.", C("START_CYCLE", dry=False)),
        # ---------------- B. goal-derived programmes
        ("B", "I'm in a hurry, so finish the wash as fast as possible.", C("START_CYCLE", program_concept="QUICK", program_source=inf, constraints={"time_priority": "HIGH"})),
        ("B", "Wash these quickly, I'm late.", C("START_CYCLE", program_concept="QUICK")),
        ("B", "These clothes are heavily soiled, get them properly clean.", C("START_CYCLE", program_concept="HEAVY", program_source=inf, soil_level="HEAVY", constraints={"cleaning_priority": "HIGH"})),
        ("B", "The clothes are very dirty, wash them please.", C("START_CYCLE", program_concept="HEAVY", program_source=inf, soil_level="HEAVY")),
        ("B", "These are delicate clothes, please be careful with them.", C("START_CYCLE", program_concept="GENTLE", program_source=inf, load_type="DELICATE", constraints={"fabric_care_priority": "HIGH"})),
        ("B", "Wash the delicate clothes.", C("START_CYCLE", program_concept="GENTLE", program_source=inf, load_type="DELICATE")),
        ("B", "Please wash these woollen clothes carefully using cold water.", C("START_CYCLE", program_concept="GENTLE", program_source=inf, load_type="WOOL", temperature="COLD", constraints={"fabric_care_priority": "HIGH"})),
        ("B", "Wash these gently.", C("START_CYCLE", program_concept="GENTLE")),
        ("B", "The clothes are only slightly dirty, give them a wash.", C("START_CYCLE", soil_level="LIGHT")),
        ("B", "Moderately dirty clothes here, wash them at 30°C.", C("START_CYCLE", soil_level="NORMAL", temperature=30)),
        ("B", "Protect the fabric, it's my good shirts. Wash them.", C("START_CYCLE", program_concept="GENTLE", program_source=inf, constraints={"fabric_care_priority": "HIGH"})),
        ("B", "I need these done quickly, use 30°C.", C("START_CYCLE", program_concept="QUICK", temperature=30)),
        ("B", "Heavily soiled work clothes, hot water please.", C("START_CYCLE", program_concept="HEAVY", program_source=inf, soil_level="HEAVY", temperature="HOT")),
        ("B", "The baby clothes are slightly dirty, wash them.", C("START_CYCLE", load_type="BABY_CLOTHES", soil_level="LIGHT")),
        ("B", "Speed matters today, wash the clothes.", C("START_CYCLE", program_concept="QUICK", program_source=inf, constraints={"time_priority": "HIGH"})),
        # ---------------- C. select only (no start)
        ("C", "Select the cotton programme but don't start it yet.", C("SELECT_PROGRAM", program_concept="COTTON")),
        ("C", "Just choose the quick programme for now.", C("SELECT_PROGRAM", program_concept="QUICK")),
        ("C", "Set the programme to Wool, I'll start it later.", C("SELECT_PROGRAM", program_concept="WOOL")),
        ("C", "Pick Eco Wash and leave it ready.", C("SELECT_PROGRAM", program_concept="ECO_WASH")),
        ("C", "Change the programme to Jeans.", C("SELECT_PROGRAM", program_concept="JEANS")),
        ("C", "I want the Delicate programme selected, don't run anything.", C("SELECT_PROGRAM", program_concept="DELICATE")),
        ("C", "Switch the programme over to Heavy.", C("SELECT_PROGRAM", program_concept="HEAVY")),
        ("C", "Select Germ Free.", C("SELECT_PROGRAM", program_concept="GERM_FREE")),
        ("C", "Put it on the Baby Wear programme but wait before starting.", C("SELECT_PROGRAM", program_concept="BABY_WEAR")),
        ("C", "Choose the Swift Wash programme, no wash yet.", C("SELECT_PROGRAM", program_concept="SWIFT_WASH")),
        ("C", "Select the mixed programme.", C("SELECT_PROGRAM", program_concept="MIXED")),
        ("C", "Make Anti Bacterial the selected programme.", C("SELECT_PROGRAM", program_concept="ANTI_BACTERIAL")),
        # ---------------- D. setting updates
        ("D", "Change the temperature to 40°C.", C("SET_TEMPERATURE", temperature=40)),
        ("D", "Make the water warm.", C("SET_TEMPERATURE", temperature="WARM")),
        ("D", "Use cold water instead.", C("SET_TEMPERATURE", temperature="COLD")),
        ("D", "Don't use hot water.", C("SET_TEMPERATURE", temperature_constraint="NOT_HOT")),
        ("D", "Please don't use cold water for this load.", C("SET_TEMPERATURE", temperature_constraint="NOT_COLD")),
        ("D", "Set the spin to 1200 rpm.", C("SET_SPIN_SPEED", spin_speed=1200)),
        ("D", "Lower the spin speed.", C("SET_SPIN_SPEED", spin_speed="LOW")),
        ("D", "Don't spin too fast.", C("SET_SPIN_SPEED", spin_speed_constraint="NOT_HIGH")),
        ("D", "Spin at 600.", C("SET_SPIN_SPEED", spin_speed=600)),
        ("D", "Turn the water level up to high.", C("SET_WATER_LEVEL", water_level="HIGH")),
        ("D", "Use less water.", C("SET_WATER_LEVEL", water_level="LOW")),
        ("D", "Set the water level to auto.", C("SET_WATER_LEVEL", water_level="AUTO")),
        ("D", "Make the wash 30 minutes long.", C("SET_WASH_DURATION", wash_duration=30)),
        ("D", "I said 30 minutes earlier, make it just 15 minutes.", C("SET_WASH_DURATION", wash_duration=15)),
        ("D", "Soak the clothes for 20 minutes.", C("SET_SOAK", soak=True, soak_duration=20)),
        ("D", "No soaking this time.", C("SET_SOAK", soak=False)),
        ("D", "Add a soak.", C("SET_SOAK", soak=True)),
        ("D", "Dry the clothes for 30 minutes.", C("SET_DRY", dry=True, dry_duration=30)),
        ("D", "Skip the drying.", C("SET_DRY", dry=False)),
        ("D", "Turn drying on.", C("SET_DRY", dry=True)),
        ("D", "Do two rinses.", C("SET_RINSE", rinse_count=2)),
        ("D", "Just one rinse please.", C("SET_RINSE", rinse_count=1)),
        ("D", "Set the rinse count to three.", C("SET_RINSE", rinse_count=3)),
        ("D", "Delay the start by 2 hours.", C("SET_DELAY", delay_duration=120)),
        ("D", "Set a 30 minute delay.", C("SET_DELAY", delay_duration=30)),
        ("D", "Actually, change the wash temperature to 30°C.", C("SET_TEMPERATURE", temperature=30)),
        ("D", "Make the spin 800 instead of 1000.", C("SET_SPIN_SPEED", spin_speed=800)),
        ("D", "Set the temperature to 60 degrees.", C("SET_TEMPERATURE", temperature=60)),
        # ---------------- E. options
        ("E", "Turn on the child lock.", C("ENABLE_OPTION", options=["CHILD_LOCK"])),
        ("E", "Switch off the child lock.", C("DISABLE_OPTION", disabled_options=["CHILD_LOCK"])),
        ("E", "Add an extra rinse.", C("ENABLE_OPTION", options=["EXTRA_RINSE"])),
        ("E", "Remove the extra rinse.", C("DISABLE_OPTION", disabled_options=["EXTRA_RINSE"])),
        ("E", "Enable prewash.", C("ENABLE_OPTION", options=["PREWASH"])),
        ("E", "I don't want the prewash.", C("DISABLE_OPTION", disabled_options=["PREWASH"])),
        ("E", "Use steam this time.", C("ENABLE_OPTION", options=["STEAM"])),
        ("E", "Turn off steam.", C("DISABLE_OPTION", disabled_options=["STEAM"])),
        ("E", "Switch on stain removal.", C("ENABLE_OPTION", options=["STAIN_REMOVAL"])),
        ("E", "Turn on drum clean.", C("ENABLE_OPTION", options=["DRUM_CLEAN"])),
        ("E", "Add stain removal and an extra rinse.", C("ENABLE_OPTION", options=["STAIN_REMOVAL", "EXTRA_RINSE"])),
        ("E", "Turn off auto dose.", C("DISABLE_OPTION", disabled_options=["AUTO_DOSE"])),
        # ---------------- F. cycle control
        ("F", "Stop the wash.", C("STOP")),
        ("F", "Pause the washing machine for now.", C("STOP")),
        ("F", "Hold on, pause it.", C("STOP")),
        ("F", "Stop it right now!", C("STOP")),
        ("F", "Put the wash on hold.", C("STOP")),
        ("F", "Cancel the wash.", C("CANCEL")),
        ("F", "Abort the cycle, I put the wrong clothes in.", C("CANCEL")),
        ("F", "End the wash completely.", C("CANCEL")),
        ("F", "Forget it, cancel everything.", C("CANCEL")),
        ("F", "Resume the paused wash.", C("RESUME")),
        ("F", "Continue the wash from where it paused.", C("RESUME")),
        ("F", "Unpause the machine.", C("RESUME")),
        ("F", "Take the wash off pause.", C("RESUME")),
        ("F", "Carry on with the paused cycle.", C("RESUME")),
        ("F", "Start a brand new cycle, not the old one.", C("START_NEW_CYCLE")),
        ("F", "Begin a fresh wash from the start.", C("START_NEW_CYCLE")),
        # ---------------- G. queries
        ("G", "How long is left on the wash?", C("QUERY_REMAINING_TIME")),
        ("G", "When will the washing be done?", C("QUERY_REMAINING_TIME")),
        ("G", "What's the machine doing right now?", C("QUERY_STATUS")),
        ("G", "Is the wash finished?", C("QUERY_STATUS")),
        ("G", "Which programme is selected?", C("QUERY_PROGRAM")),
        ("G", "What cycle is it running?", C("QUERY_PROGRAM")),
        ("G", "How many minutes remain?", C("QUERY_REMAINING_TIME")),
        ("G", "Tell me the status of the washer.", C("QUERY_STATUS")),
        # ---------------- H. multi-stage soak / wash / dry
        ("H", "Can you soak the clothes for 15 minutes before starting the wash?", C("START_CYCLE", soak=True, soak_duration=15)),
        ("H", "Soak the clothes for 30 minutes, then wash them on a gentle cycle.", C("START_CYCLE", program_concept="GENTLE", soak=True, soak_duration=30)),
        ("H", "Start with a 10-minute soak, then run a 15 minute wash at 30°C.", C("START_CYCLE", soak=True, soak_duration=10, wash_duration=15, temperature=30)),
        ("H", "Soak for 20 minutes, wash on cotton for 40, then dry for 30 minutes.", C("START_CYCLE", program_concept="COTTON", soak=True, soak_duration=20, wash_duration=40, dry=True, dry_duration=30)),
        ("H", "Wash on quick for 15 minutes and then dry them for 20 minutes.", C("START_CYCLE", program_concept="QUICK", wash_duration=15, dry=True, dry_duration=20)),
        ("H", "Give the jeans a 45 minute soak and then a jeans wash.", C("START_CYCLE", program_concept="JEANS", load_type="JEANS", soak=True, soak_duration=45)),
        ("H", "Wash the clothes and dry them afterwards.", C("START_CYCLE", dry=True)),
        ("H", "Soak first, then wash at 40°C.", C("START_CYCLE", soak=True, temperature=40)),
        ("H", "Wash for 30 minutes, then dry for 10 minutes.", C("START_CYCLE", wash_duration=30, dry=True, dry_duration=10)),
        ("H", "A 5 minute soak before a heavy wash please.", C("START_CYCLE", program_concept="HEAVY", soak=True, soak_duration=5)),
        # ---------------- I. requests the washer cannot do
        ("I", "Turn on the living room lights.", R),
        ("I", "Switch off the TV.", R),
        ("I", "Make me a coffee.", R),
        ("I", "Switch the washing machine's power off.", R),
        ("I", "Power the washer on, just turn it on.", R),
        ("I", "Set the spin to 2000 rpm.", R),
        ("I", "Wash at 10°C.", R),
        ("I", "Spin at 300 rpm.", R),
        ("I", "Wash the cottons on cotton and the wool on wool at the same time.", R),
        ("I", "After 30 minutes, cancel the wash automatically.", R),
        ("I", "Every morning at 7, start a quick wash.", R),
        ("I", "Run a quick cycle now and a heavy cycle later.", R),
        ("I", "Set the temperature to 75 degrees.", R),
        ("I", "Order more detergent online.", R),
        # ---------------- J. owner's 24 sentences (2026-12-01) not already above, labelled in v10
        ("J", "Hey, can you get the laundry started? I need my clothes ready in about half an hour.", C("START_CYCLE", program_concept="QUICK", program_source=inf, constraints={"time_priority": "HIGH"})),
        ("J", "The clothes smell a bit sweaty, so use warm water and a normal wash cycle, not a quick one.", C("START_CYCLE", program_concept="NORMAL", stain_type="SWEAT", temperature="WARM")),
        ("J", "I've got some muddy jeans here. Can you soak them for 15 minutes and then run a heavy duty wash?", C("START_CYCLE", program_concept="HEAVY", load_type="JEANS", stain_type="DIRT", soak=True, soak_duration=15)),
        ("J", "These are delicate clothes, so please wash them gently at a low speed.", C("START_CYCLE", program_concept="GENTLE", load_type="DELICATE", spin_speed="LOW")),
        ("J", "Wash my cotton clothes in warm water at 40°C.", C("START_CYCLE", load_type="COTTON", temperature=40)),
        ("J", "I'm in a hurry, so use the fastest wash cycle you have.", C("START_CYCLE", program_concept="QUICK", program_source=inf, constraints={"time_priority": "HIGH"})),
        ("J", "These clothes are really dirty, so wash them thoroughly at 60°C.", C("START_CYCLE", program_concept="HEAVY", program_source=inf, soil_level="HEAVY", temperature=60, constraints={"cleaning_priority": "HIGH"})),
        ("J", "Please wash these woollen clothes carefully using cold water and a low spin speed.", C("START_CYCLE", program_concept="GENTLE", program_source=inf, load_type="WOOL", temperature="COLD", spin_speed="LOW", constraints={"fabric_care_priority": "HIGH"})),
        ("J", "Actually, change the wash temperature to 40°C and keep the cycle time at 20 minutes.", C("SET_TEMPERATURE", temperature=40, wash_duration=20)),
        ("J", "Don't start washing yet; just soak the clothes for 10 minutes and wait for my next instruction.", C("SET_SOAK", soak=True, soak_duration=10)),
        ("J", "Wash these clothes quickly, but don't use a high spin speed because they're delicate.", C("START_CYCLE", program_concept="QUICK", load_type="DELICATE", spin_speed_constraint="NOT_HIGH")),
        ("J", "Can you run a normal wash at 40°C with a spin speed of 1000 RPM?", C("START_CYCLE", program_concept="NORMAL", temperature=40, spin_speed=1000)),
        ("J", "These bedsheets are heavily soiled, so use a longer wash cycle with warm water.", C("START_CYCLE", program_concept="HEAVY", program_source=inf, soil_level="HEAVY", temperature="WARM")),
        ("J", "I said 30 minutes earlier, but make it just 15 minutes and use cold water.", C("SET_WASH_DURATION", wash_duration=15, temperature="COLD")),
        ("J", "Please don't use cold water for this load; set it to 40°C and start a gentle wash at 600 RPM.", C("START_CYCLE", program_concept="GENTLE", temperature=40, spin_speed=600)),
    ]
    return rows


def main():
    c10 = vs.load_contract(sys.argv[1])
    rows = build(c10)
    texts = [t for _, t, _ in rows]
    assert len(texts) == len(set(texts)), "duplicate sentence"
    out = HERE / "realworld_v10_test.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for i, (cat, t, o) in enumerate(rows, 1):
            c10.validate_output(o)
            f.write(json.dumps({"id": f"RW-{i:03d}", "category": cat, "input": t, "output": o}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "rows", dict(Counter(c for c, _, _ in rows)))


if __name__ == "__main__":
    main()
