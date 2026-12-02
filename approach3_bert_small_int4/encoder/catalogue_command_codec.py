"""Explicit v8 transport; earlier codecs/contracts remain frozen."""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data'))
import command_contract_v8 as contract
from compact_command_codec import KEYS as OLD_KEYS, _unique_object

KEYS={**OLD_KEYS,'spin_duration':'sd','spin_duration_source':'sds',
      'delay_duration':'dl','delay_duration_source':'dls','dry_mode':'ym','dry_mode_source':'yms',
      'heater_mode':'hm','heater_mode_source':'hms','custom_wash_mode':'cm','custom_wash_mode_source':'cms'}
REVERSE={value:key for key,value in KEYS.items()}
assert set(KEYS)==set(contract.DEFAULTS) and len(REVERSE)==len(KEYS)


def target(command, *, schema_version=8):
    if type(schema_version) is not int or schema_version!=8:
        raise ValueError('Catalogue codec requires schema version 8')
    contract.validate_output(command)
    if command=={'reject':True}: return '{"reject":true}'
    return json.dumps({KEYS[k]:v for k,v in command.items() if k=='intent' or v!=contract.DEFAULTS[k]},
                      ensure_ascii=False,separators=(',',':'),allow_nan=False)


def parse_prediction(raw, *, schema_version=8):
    if type(schema_version) is not int or schema_version!=8:
        raise ValueError('Catalogue codec requires schema version 8')
    compact=json.loads(raw,object_pairs_hook=_unique_object,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if isinstance(compact,dict) and set(compact)=={'reject'} and compact['reject'] is True:
        return compact
    if not isinstance(compact,dict) or set(compact)-set(REVERSE):
        raise ValueError('Unknown v8 compact keys')
    command=copy.deepcopy(contract.DEFAULTS)
    command.update({REVERSE[k]:v for k,v in compact.items()})
    contract.validate_command(command)
    return command


def parse_handoff(raw, *, checkpoint_schema_version, expected_schema_version):
    if type(checkpoint_schema_version) is not int or type(expected_schema_version) is not int or checkpoint_schema_version!=8 or expected_schema_version!=8:
        raise ValueError('Checkpoint/consumer must both explicitly use schema version 8')
    return {'schema_version':8,'command':parse_prediction(raw,schema_version=8)}
