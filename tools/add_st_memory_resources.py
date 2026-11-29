"""Add read-only legacy ST slot-0 resources to an existing MTW memory.json.
Run with GameManager stopped. Never replace unrelated configuration entries.
"""
import argparse
import json
from pathlib import Path


def update(path):
    original=path.read_bytes()
    data=json.loads(original)
    resources=data['resources']
    additions={name: {'type': 'single', 'length': 4, 'availability': 1,
                      'address': address, 'description': 'Legacy TW slot 0 EVA; diagnostic only',
                      'confidence': 'uncertain'} for name,address in (
                          ('STLegacyBlooperMultiplier0','0x80000AA0'),
                          ('STLegacyBaseSpeed0','0x80000DB0'))}
    for name,value in additions.items():
        if name in resources and resources[name]!=value:
            raise ValueError(f'Conflicting resource: {name}')
    if all(name in resources for name in additions): return
    resources.update(additions)
    backup=path.with_name(path.name+'.ai4i3b.bak')
    if not backup.exists(): backup.write_bytes(original)
    tmp=path.with_name(path.name+'.ai4i3b.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('memory_json',type=Path)
    update(parser.parse_args().memory_json)
