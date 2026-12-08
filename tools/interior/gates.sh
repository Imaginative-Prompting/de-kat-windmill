#!/bin/zsh
# The stage-door work's gates, every step's exit recorded. The steps run one after another (GPU, empty here, can hold a
# job-queue prefix for each).
#   tools/interior/gates.sh <checkout dir> <tag> [model|app]
# model: build the GLB, dump, object gate, check_glb, check_mesh, then the clash gate alone on that GLB.
# app:   only on a clash gate at zero for this very GLB: pack + build check (never started while another run holds the
#        pack lock), then the app tests.
# No third argument runs both. Writes <checkout>/blender/out/gates-<tag>/: one .log per step, dump.npz, object-gate.md,
# check_mesh.json, clash/, SUMMARY (one line per step: name exit) and DONE.
set -u
LANE=${1:A}; TAG=$2; WHAT=${3:-all}
MAIN=$LANE                             # the checkout (local/ holds the pack lock and the venv)
GPU=()                                 # an optional job-queue command for each step; empty runs it directly
# q [--est <min>] [--label <text>] -- <command…>: the command, through $GPU (given the estimate and label) when it is set
q() { local qa=(); while [[ $1 != -- ]]; do qa+=("$1"); shift; done; shift; if (( ${#GPU} )); then "${GPU[@]}" "${qa[@]}" -- "$@"; else "$@"; fi }
OUT=$LANE/blender/out/gates-$TAG; mkdir -p $OUT; rm -f $OUT/DONE
cd $LANE
step() { local name=$1; shift; "$@" > $OUT/$name.log 2>&1; local rc=$?; echo "$name $rc" >> $OUT/SUMMARY; return $rc }
glb_sha() { shasum -a 256 blender/out/mill-grey.glb | cut -d' ' -f1 }
finish() { touch $OUT/DONE; cat $OUT/SUMMARY; exit $1 }
# prints the holder and succeeds while a live pack holds the lock (a dead holder's lock is cleared by the next pack)
lock_busy() { python3 - $MAIN/local/pack.lock <<'EOF'
import json, os, sys
try:
    held = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
for pid in [held.get('pid'), *held.get('pids', [])]:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    except PermissionError:
        pass
    print(held.get('who'), 'since', held.get('since'))
    sys.exit(0)
sys.exit(1)
EOF
}

if [[ $WHAT != app ]]; then
  rm -f $OUT/SUMMARY $OUT/clash.sha
  step build q --est 4 --label "windmill entry build $TAG" -- \
    blender -b --factory-startup --python-exit-code 1 -P blender/build_mill.py -- --out blender/out/mill-grey.glb || finish 1
  step dump q --est 2 --label "windmill entry dump $TAG" -- \
    blender -b blender/out/mill-grey.blend -P tools/interior/dump_region.py -- $OUT/dump.npz -6 6 -6 6 4.5 9.6
  step object_gate q --est 1 --label "windmill entry object gate $TAG" -- \
    $MAIN/local/venv/bin/python tools/interior/object_gate.py blender/measured/stage-door.json \
    blender/measured/stage-door-gate.json $OUT/dump.npz $OUT/object-gate.md
  step check_glb python3 blender/check_glb.py blender/out/mill-grey.glb
  step check_mesh q --est 5 --label "windmill entry check_mesh $TAG" -- \
    blender -b --factory-startup -P blender/check_mesh.py -- blender/out/mill-grey.glb --connectivity --joinery --json $OUT/check_mesh.json
  step clash q --est 7 --label "windmill entry clash $TAG" -- \
    zsh -c "cd app && node tools/clash/check.mjs ../blender/out/mill-grey.glb --out $OUT/clash --no-stills" && glb_sha > $OUT/clash.sha
fi
if [[ $WHAT != model ]]; then
  if [[ ! -f $OUT/clash.sha ]] || [[ "$(<$OUT/clash.sha)" != "$(glb_sha)" ]]; then
    echo "pack_not_run no zero clash gate for this GLB" >> $OUT/SUMMARY; finish 1
  fi
  if holder=$(lock_busy); then
    echo "pack_not_run lock held by $holder" >> $OUT/SUMMARY; finish 75
  fi
  # the app's asset step packs the shipped GLB with tools/pack/pack.mjs (clash gate on the exact bytes)
  step build_check q --est 20 --label "windmill entry pack + build check $TAG" -- zsh -c "cd app && npm run build:check" || finish 1
  step app_test q --est 3 --label "windmill entry app tests $TAG" -- zsh -c "cd app && npm test" || finish 1
  shasum -a 256 app/public/models/mill-grey.glb | sed 's/^/packed /' >> $OUT/SUMMARY
fi
finish 0
