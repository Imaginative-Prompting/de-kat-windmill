"""Schedule cross-visit photo matching for time spans identified during a contact-sheet review."""
import argparse
import itertools
import json
from pathlib import Path

from decode import TRACK, write_json


def append(clip, episodes):
    root=TRACK/clip
    path=root/"bridge-pairs.json"
    original=json.loads(path.read_text())
    pairs=set()
    for first,second in episodes:
        for group in (first,second):
            for f in group:
                pairs.add((f,f+3))
        for f,g in itertools.product(first,second):
            pairs.add(tuple(sorted((f,g))))
    write_json(path,original+sorted(pairs-set(map(tuple,original))))
    print("Added",len(pairs-set(map(tuple,original))),"multi-visit pairs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("clip");p.add_argument("schedule",type=Path)
    a=p.parse_args();append(a.clip,json.loads(a.schedule.read_text())["episodes"])
