"""Visually transcribed catalogue evidence, not an executable device registry."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = 'Lloyd-Washing-Machine-Catalogue.pdf'
PDF_SHA256 = '3c97d52a1188f971ca3d469be0cbc15ea955aafcd593f712a269eec9ad87a2fb'

# Exact printed names are retained. Only spelling/lexical aliases are grouped;
# different marketing programme names remain different semantic IDs.
PROGRAMMES = {
    'MY_CYCLE': ['My Cycle', 'My cycle'], 'COTTON': ['Cotton'],
    'SYNTHETIC': ['Synthetic'], 'MIXED': ['Mix', 'Mix Wash', 'Mixed'],
    'BABY_CARE': ['Baby Care'], 'SPORTS': ['Sports'], 'JEANS': ['Jeans'],
    'QUICK_45_15': ['Quick 45 - 15'], 'STEAM_TREAT': ['Steam Treat'],
    'ECO_40_60': ['ECO 40-60'], 'TWENTY_C': ['20 C'], 'WOOL': ['Wool', 'Woollen'],
    'SPIN': ['Spin Only'], 'DRUM_CLEAN': ['Drum Clean'], 'BED_LINEN': ['Bed Linen'],
    'SWIFT_15': ['Swift 15'], 'RINSE_SPIN': ['Rinse & Spin'],
    'SELF_CLEAN': ['Self clean'], 'INTENSIVE': ['Intensive'],
    'NORMAL': ['Normal', 'Normal Wash'], 'ECO_WASH': ['Eco Wash'],
    'STAIN_WASH': ['Stain Wash'], 'ANTI_BACTERIAL': ['Anti Bacterial', 'Anti-Bacterial'],
    'QUICK': ['Quick', 'Quick Wash'], 'DELICATE': ['Delicate'],
    'TUB_CLEAN': ['Tub clean', 'Tub Clean'], 'DOWNLOADED': ['Downloaded'],
    'FAVOURITE': ['Favourite'], 'WHITES': ['Whites'], 'ACTIVE_PRO': ['Active Pro'],
    'REGULAR': ['Regular'], 'POWER': ['Power'], 'STAIN_REMOVER': ['Stain Remover'],
    'WHITE_CLOTHS': ['White Cloths'], 'ENERGY_SAVER': ['Energy Saver'],
    'WRINKLE_FREE': ['Wrinkle Free'], 'AQUA_SAVER': ['Aqua Saver'],
    'DRUM_HYGIENE': ['Drum Hygiene'], 'HEAVY': ['Heavy', 'Heavy Wash'],
    'POWER_SAVER': ['Power Saver'], 'WATER_SAVER': ['Water Saver'],
    'SWIFT_WASH': ['Swift Wash'], 'SOFT_WASH': ['Soft Wash'],
    'SMART_SELECT': ['Smart Select'], 'SYNTHETIC_SARI': ['Synthetic/Sari'],
    'COTTON_30': ['Cotton 30 C'], 'AIR_DRY_SPIN': ['Air Dry/Spin'],
    'GENTLE': ['Gentle', 'Gentle Wash'], 'BABY_WEAR': ['Baby Wear'],
    'STRONG_WASH': ['Strong Wash'], 'INTENSE': ['Intense'], 'ULTRA_PLUS': ['Ultra+'],
    'STRONG': ['Strong'], 'STRONGEST': ['Strongest'], 'WARM_MIX': ['Warm Mix'],
    'HOT_WASH': ['Hot Wash'], 'STAIN_FREE': ['Stain-Free'], 'GERM_FREE': ['Germ-Free'],
}

TRU = 'MY_CYCLE COTTON SYNTHETIC MIXED BABY_CARE SPORTS JEANS QUICK_45_15 STEAM_TREAT ECO_40_60 TWENTY_C WOOL SPIN DRUM_CLEAN'
STEAM = 'COTTON SYNTHETIC BABY_CARE BED_LINEN TWENTY_C MIXED WOOL ECO_40_60 SWIFT_15 RINSE_SPIN SPIN MY_CYCLE SELF_CLEAN INTENSIVE'
IOT = 'NORMAL MIXED JEANS ECO_WASH STAIN_WASH ANTI_BACTERIAL QUICK DELICATE TUB_CLEAN DOWNLOADED'
PRO_H = 'NORMAL MIXED JEANS ECO_WASH STAIN_WASH ANTI_BACTERIAL SWIFT_15 DELICATE TUB_CLEAN FAVOURITE'
PRO = 'NORMAL MIXED JEANS ECO_WASH WHITES ACTIVE_PRO SWIFT_15 DELICATE TUB_CLEAN FAVOURITE'
FIVE = 'DELICATE GENTLE NORMAL INTENSE ULTRA_PLUS'


def group(page, name, models, programmes, **facts):
    return dict(pdf_page=page, printed_page=page-1, series=name,
                model_codes=models.split(), programme_ids=programmes.split(), **facts)


GROUPS = [
    group(52, 'Tru Auto Dos', 'F104TAGGB', TRU, spin_rpm=[0,600,800,1000,1200,1500]),
    group(52, 'Tru Auto Dos', 'F903TAGGB', TRU, spin_rpm=[0,600,800,1000,1200,1400]),
    group(52, 'Tru Slim', 'F804TSGGB', TRU, spin_rpm=[0,400,600,800,1000,1200,1400]),
    group(52, 'Tru Slim', 'F703TSGGB', TRU, spin_rpm=[0,400,600,800,1000,1200]),
    group(52, 'Intelli Steam', 'F80DK1', STEAM, spin_rpm=[0,400,600,800,1000,1200,1400]),
    group(52, 'Intelli Steam', 'F70DK1', STEAM, spin_rpm=[0,400,600,800,1000,1200,1400]),
    group(53, 'Novante IoT', 'T955N12CB T855N12CB', IOT),
    group(53, 'Novante IoT', 'T955N12SS T855N12SS T805N12SS', IOT),
    group(53, 'Novante Pro H', 'T805N42CB', PRO_H),
    group(53, 'Novante Pro H', 'T955N40EB T855N40EB T755N40EB', PRO_H),
    group(53, 'Novante Pro', 'T805N52EB', PRO),
    group(53, 'Novante Pro', 'T955N50EB T755N50EB', PRO),
    group(54, 'Lenea Pro H', 'T905L40CB T805L40CB T755L40CB', PRO_H),
    group(54, 'Lenea Pro', 'T905L50EB T805L50EB T755L50EB', PRO),
    group(54, 'NeoXL H / Neo+ H', 'T115NHPMB T105NHPMB T805NHPMB',
          'REGULAR POWER STAIN_REMOVER ANTI_BACTERIAL WHITE_CLOTHS ENERGY_SAVER WRINKLE_FREE RINSE_SPIN AQUA_SAVER DRUM_HYGIENE'),
    group(54, 'EstelloXL H / Estello+ H', 'T105EHPMB T805EHPMB',
          'NORMAL HEAVY STAIN_REMOVER ANTI_BACTERIAL WHITE_CLOTHS POWER_SAVER WATER_SAVER WRINKLE_FREE RINSE_SPIN DRUM_CLEAN'),
    group(54, 'EstelloXL / Estello+', 'T105ESOIG T755ESOIG',
          'NORMAL HEAVY SWIFT_WASH SOFT_WASH STAIN_REMOVER POWER_SAVER WATER_SAVER WRINKLE_FREE RINSE_SPIN DRUM_CLEAN'),
    group(55, 'Estello Executive', 'T705ETRMB', 'SMART_SELECT TUB_CLEAN SYNTHETIC_SARI COTTON_30 QUICK WOOL WHITES JEANS AIR_DRY_SPIN GENTLE'),
    group(55, 'Neo Executive', 'T705NORIG', 'SMART_SELECT TUB_CLEAN SYNTHETIC_SARI COTTON_30 QUICK WOOL WHITES JEANS AIR_DRY_SPIN GENTLE'),
    group(55, 'Aquamatic+', 'T805AMGLG T705AMGLG', 'NORMAL SWIFT_WASH GENTLE STAIN_REMOVER ENERGY_SAVER HEAVY BABY_WEAR DRUM_HYGIENE'),
    group(55, 'Jazz+', 'T755JAGBK', 'NORMAL QUICK DELICATE STAIN_REMOVER ECO_WASH STRONG_WASH BABY_WEAR DRUM_CLEAN'),
    group(55, 'Jazz+', 'T705JAGCG T655JAGCG', 'NORMAL QUICK DELICATE STAIN_REMOVER ECO_WASH STRONG_WASH BABY_WEAR DRUM_CLEAN'),
    group(56, 'elante pluss', '145EPHPC', FIVE, soak=True, detergent_mix=True, spin_timer_min=10),
    group(56, 'elante pluss', '125EPHVG 125EPHIB', FIVE, soak=True, detergent_mix=True, spin_timer_min=10),
    group(56, 'elante pluss', '105EPAVG', 'GENTLE NORMAL STRONG STRONGEST', soak=True, detergent_mix=True, spin_timer_min=10),
    group(56, 'elanteXL', '805EXAPC 805EXAVG', 'GENTLE NORMAL STRONG STRONGEST', soak=True, detergent_mix=True, spin_timer_min=10),
    group(56, 'elante', '75AVGEL', 'GENTLE NORMAL STRONG STRONGEST', soak=True, detergent_mix=True, spin_timer_min=10),
    group(56, 'elante', '755ELDDM 755ELDDG', 'GENTLE NORMAL STRONG', soak=True, detergent_mix=False, spin_timer_min=5),
    group(57, 'Digi Grande H', '905GH1VG', 'WARM_MIX HOT_WASH STAIN_FREE GERM_FREE GENTLE NORMAL MIXED STRONG', soak=True, detergent_mix=True, spin_timer_min=10),
    group(57, 'grande', '90HSGEX 90HVGEX', FIVE, soak=True, detergent_mix=True, spin_timer_min=10),
    group(57, 'elante pluss-Atom', '145EPDDG 145EPADDG', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=10),
    group(57, 'grande-Atom', '905GADDG', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=10),
    group(57, 'elante XL-Atom', '805EXDDG', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=5),
    group(57, 'elante-ION', '705EEDDG', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=5),
    group(57, 'Aria', '905ARHPC 905ARHVG', FIVE, soak=True, detergent_mix=True, spin_timer_min=10, swift_dry=True),
    group(58, 'Aria', '905AONIB', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=10, swift_dry=True),
    group(58, 'Aria', '805ARJPC 805ARJVG', FIVE, soak=True, detergent_mix=True, spin_timer_min=5, swift_dry=True),
    group(58, 'Aria', '805AODIB', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=5, swift_dry=True),
    group(58, 'Aria', '705ARDVG', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=5, swift_dry=True),
    group(58, 'Aria', '705AODIB', 'GENTLE NORMAL STRONG', soak=False, detergent_mix=False, spin_timer_min=5, swift_dry=True),
]

# These IDs represent requested functions, not an assertion of a switch/API.
FUNCTIONS = {
    'STEAM': (['steam wash'], [9,52]),
    'STEAM_HYGIENE': (['Steam Hygiene'], [52]),
    'INTELLI_STEAM': (['Intelli Steam', 'Intelli-Steam'], [12,52]),
    'AUTO_DOSE': (['Auto Dose', 'Auto Dos', 'Liquid Auto Dosage'], [8,52]),
    'STAIN_MASTER': (['Stain Master'], [11,52]),
    'BOOST_WASH': (['Boost Wash'], [11,52]),
    'INSTA_WASH': (['Insta Wash'], [18,52,53]),
    'SHOWER_RINSE': (['Shower Rinse'], [18,53,54]),
    'SPECIAL_DETERGENT_MIX': (['Special Detergent Mix Cycle'], [32,35,43,56,57,58]),
    'WATER_SHOWER_360': (['360 degree Water Shower'], [32,43,56,57,58]),
    'CHILD_LOCK': (['Child Lock'], [28]),
    'SELF_STERILIZATION_90': (['90 C Self Sterilization'], [52]),
    'AQUA_SAVE_WASH': (['Aqua Save Wash'], [27]),
    'ANTI_TANGLE': (['anti-tangle'], [19]),
}


def inventory():
    programmes = []
    for key, aliases in PROGRAMMES.items():
        owners = [g for g in GROUPS if key in g['programme_ids']]
        assert owners, key
        programmes.append(dict(id=key, printed_names=aliases,
                               pdf_pages=sorted({g['pdf_page'] for g in owners}),
                               model_codes=sorted({m for g in owners for m in g['model_codes']})))
    return {
        'inventory_version': 1, 'prepared_on': '2026-10-17',
        'source_file': PDF, 'source_sha256': PDF_SHA256,
        'method': 'Assistant visual transcription of complete PDF tables 52-58 and feature pages; all 60 pages inspected as contact sheets. Not OCR or independent human review.',
        'model_code_policy': 'Printed table codes without asterisk; prefixes are not guessed. Codes are provenance, not discovered device identities.',
        'scope': 'Named programmes, numeric settings and requestable functions across all specification-table models; technical features classified separately.',
        'models': GROUPS, 'programmes': programmes,
        'requested_functions': [dict(id=k, names=v[0], pdf_pages=v[1],
                                     controllability='requires_manual_and_adapter_verification') for k,v in FUNCTIONS.items()],
        'settings': {'temperature': ['COLD',20,30,40,60,90],
                     'qualitative_temperature': ['WARM','HOT'],
                     'heater_modes': ['STEAM','GERM_FREE','HOT','WARM'],
                     'custom_wash_modes': ['MAX_DRY','EXTRA','MEDIUM','GENTLE'],
                     'panel_mode_evidence_pages': [19],
                     'spin_rpm': [0,400,600,800,1000,1200,1400,1500],
                     'pdf_pages': [52], 'programme_specific_combinations': 'unknown',
                     'water_levels': 'Four levels listed on semi-automatic models; numeric control labels not supplied.',
                     'timer_evidence': 'Pages 56-58 list 15-minute wash cycle, 25-minute soak plus detergent mix, 5/10-minute spin timers. Combined timing is not an independent soak limit.'},
        'other_represented_functions': [
            {'name':'Soak / Active Soak','representation':'soak','pdf_pages':[35,56,57,58]},
            {'name':'Swift Dry','representation':'dry_mode=SWIFT_DRY','pdf_pages':[57,58]},
            {'name':'Vented Drying','representation':'dry_mode=VENTED_DRY; independent selection unverified','pdf_pages':[27]},
            {'name':'Reload','representation':'REQUEST_RELOAD','pdf_pages':[52]},
            {'name':'My Cycle save','representation':'SAVE_FAVOURITE','pdf_pages':[13]},
            {'name':'Delay panel control','representation':'delay_duration in minutes; range and start/end semantics require manual','pdf_pages':[13]},
        ],
        'not_generic_command_toggles': [
            'BLDC/induction/F-shield motor', 'Intellivents', '5D Ultra Wash / 8 Hi Wave pulsator technology',
            '8/10/12 iSense, auto balancing and protective sensors', 'Near Zero Pressure Wash technology',
            'Auto Restart / Memory Backup', 'N9 Germi Kill material',
            'toughened/soft-closing lids, big door, reinforced drum', 'filters, wheels, castors, trays, displays',
            'heater hardware, capacity, colours, dimensions, wattage, warranty, star rating',
            'IoT/Wash Genie/Havells One connection and library infrastructure',
            'wash-cycle end buzzer (presence does not establish mute control)',
        ],
        'unresolved': [
            'Page 37 lists Delicate/Gentle/Normal/Strong for 805EXAPC and 805EXAVG; page 56 instead lists Gentle/Normal/Strong/Strongest. Keep both in shared vocabulary; do not finalize those model capabilities from this conflicting evidence.',
            'Custom wash-mode panel labels on page 19 are retained literally; they do not establish a numeric speed, rinse count or heating method.',
            'PREWASH and EXTRA_RINSE are legacy semantic extensions, not confirmed catalogue add-ons.',
            'No proof of heated tumble drying; generic dry requests do not specify a heating method.',
            'Standalone RINSE/DRAIN are legacy operation concepts, not separately established catalogue programme names.',
            'Quick 45 - 15 retained as printed; do not assume two independent selectable cycles without manual.',
            'Programme/option compatibility, defaults, delay limits and controller APIs require model manuals.',
            'Illustrative panel on page 13 includes a Cupboard Dry marking inconsistent with the programme table; not evidence for a heated-dry product capability.',
        ],
        'hardware_authorization': False,
    }


if __name__ == '__main__':
    if hashlib.sha256((ROOT/PDF).read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError('Catalogue changed')
    dest=ROOT/'data/metadata/lloyd_catalogue_inventory_v1.json'
    if dest.exists():
        raise FileExistsError('Preserve the inventory; use an explicit reviewed revision')
    dest.write_text(json.dumps(inventory(),indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'models':sum(len(g['model_codes']) for g in GROUPS),
                      'programmes':len(PROGRAMMES),'requested_functions':len(FUNCTIONS)}))
