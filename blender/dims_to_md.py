#!/usr/bin/env python3
"""Generate docs/dimensions.md from blender/dimensions.json (never edit the .md by hand).

    python3 blender/dims_to_md.py            # writes docs/dimensions.md
    python3 blender/dims_to_md.py --check    # exits 1 if docs/dimensions.md is out of date
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, 'dimensions.json')
DST = os.path.join(ROOT, 'docs', 'dimensions.md')

GROUPS = [
    ('site', 'The site (open data)'), ('shed', 'The shed'), ('drying_shed', 'The drying shed'), ('dock', 'The crane dock'),
    ('octagon', 'The octagon'), ('stage', 'The stage'), ('floors', 'Floors'), ('red_room', 'The Red Room'),
    ('pairs', 'The runner pairs'), ('cap', 'The cap'), ('tail', 'Tail'), ('winding_wheel', 'Winding wheel'),
    ('windshaft', 'Windshaft'), ('sails', 'Sails'), ('gears', 'Gearing (all wheels)'), ('brake_wheel', 'Brake wheel'),
    ('brake', 'Brake'), ('wallower', 'Wallower'), ('upright_shaft', 'Upright shaft'), ('lantern', 'Lantern'),
    ('stone_wheel', 'Stone wheels'), ('spindles', 'Stone spindles'), ('beds', 'Bed stones'), ('runners', 'Runners'),
    ('runner_frame', 'Runner frames'), ('sweeps', 'Sweeps'), ('lower_wallower', 'Lower wallower'),
    ('camshaft', 'Camshaft'), ('cam_wheel', 'Cam wheel'), ('kapperij', 'Chopping tub (kapperij)'),
]


def fmt(v):
    if isinstance(v, list) and len(v) > 6 and all(isinstance(x, list) for x in v):
        return f'{len(v)} points (see the JSON)'
    if isinstance(v, float):
        return f'{v:g}'
    if isinstance(v, dict):
        return ', '.join(f'{k}: {fmt(x)}' for k, x in v.items())
    if isinstance(v, list):
        return '[' + ', '.join(fmt(x) for x in v) + ']'
    return str(v)


def esc(s):
    return str(s).replace('|', '\\|').replace('\n', ' ')


def render():
    data = json.load(open(SRC))
    dims = data['dims']
    conf = Counter(v['confidence'] for v in dims.values())
    out = ['# De Kat: dimension sheet', '',
           '_Generated from `blender/dimensions.json` by `blender/dims_to_md.py`; edit the JSON, never this file._', '',
           f"{len(dims)} dimensions: **{conf.get('record', 0)} record**, **{conf.get('measured', 0)} measured**, "
           f"**{conf.get('estimated', 0)} estimated**. Every value has its source and method; `estimated` ones are reasoned, "
           'and say from what.', '',
           '**Frame:** ' + data['frame']['units'] + '; ' + data['frame']['axes'] + '; origin at ' + data['frame']['origin'] + '.',
           '', '**Sources:**', '']
    for k, v in data['frame']['sources'].items():
        out.append(f'- `{k}`: {v}')
    out.append('')
    seen = set()
    for prefix, title in GROUPS:
        keys = [k for k in dims if k.split('.')[0] == prefix]
        if not keys:
            continue
        out += [f'## {title}', '', '| Key | Value | Unit | Confidence | Source | Method |', '|---|---|---|---|---|---|']
        for k in keys:
            d = dims[k]
            out.append(f"| `{k}` | {esc(fmt(d['value']))} | {esc(d['unit'])} | {d['confidence']} | {esc(d['source'])} | {esc(d['method'])} |")
            seen.add(k)
        out.append('')
    rest = [k for k in dims if k not in seen]
    if rest:
        out += ['## Other', '', '| Key | Value | Unit | Confidence | Source | Method |', '|---|---|---|---|---|---|']
        for k in rest:
            d = dims[k]
            out.append(f"| `{k}` | {esc(fmt(d['value']))} | {esc(d['unit'])} | {d['confidence']} | {esc(d['source'])} | {esc(d['method'])} |")
        out.append('')
    return '\n'.join(out)


def main():
    text = render()
    if '--check' in sys.argv:
        cur = open(DST).read() if os.path.exists(DST) else ''
        if cur != text:
            print('docs/dimensions.md is out of date: run python3 blender/dims_to_md.py')
            sys.exit(1)
        print('docs/dimensions.md is up to date')
        return
    with open(DST, 'w') as f:
        f.write(text)
    print(f'wrote {DST}')


if __name__ == '__main__':
    main()
