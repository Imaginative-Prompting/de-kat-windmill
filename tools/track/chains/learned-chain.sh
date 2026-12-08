#!/bin/bash
cd "$(dirname "$0")/../../.." || exit 2   # the repo root
G() { while [[ $1 != -- ]]; do shift; done; shift; "$@"; }   # G <queue flags...> -- <command...>: runs the command
ENV="nice -n 10"
run() {
  local C=$1 D=$2 REFS=$3 FOC=$4; shift 4
  G --class cpu-heavy --mem-gb 8 --est 6 --label "windmill track $C $(basename $D) learned pairs (mps)" -- $ENV local/venv/bin/python tools/track/learned_pairs.py match $D --pairs pairs-learned.txt --device mps > $D/learned.log 2>&1; echo "$C $D match exit $?"; grep '^{' $D/learned.log
  [ -f $D/learned/pairs.json ] || return
  G --class cpu --est 3 --label "windmill track $C $(basename $D) learned augment" -- nice -n 10 local/venv/bin/python tools/track/learned_pairs.py augment $D > $D/augment.log 2>&1; echo "aug exit $?"; grep '^{' $D/augment.log | cut -c1-400
  G --class cpu --est 10 --label "windmill track $C $(basename $D) map align (learned)" -- nice -n 10 local/venv/bin/python tools/track/register_clip.py $C --refs $REFS --focal-mm $FOC --destination $D --steps map align "$@" > $D/map-learned.log 2>&1; echo "map exit $?"
  python3 -c "import json;d=json.load(open('$D/register.json'));print(d.get('verdict'),d.get('used_model'),d.get('sim3'),d.get('frames'),[m for m in d['models'] if m['clip_frames']][:6])"
}
run 2040 local/track/2040/candidate-2026-12-05 2052:0-536:3 15.78
for R in 1702-1876 0-282; do run 2053 local/track/2053/candidate-2026-12-05/r$R 2053:283-1701:4 15.666724 --range $R; done
