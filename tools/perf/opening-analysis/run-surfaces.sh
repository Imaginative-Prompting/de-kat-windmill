#!/bin/bash
# Replay only the two reported views. The full twelve-route run has its own trigger.
set -u
if [[ ${1:-} != --run ]]; then
  [[ $# == 2 && -f $1/crop-locations.json && ! -e $2 ]] || exit 2
  lane=$(pwd -P);diag=$(cd "$1" && pwd -P) || exit 2
  mkdir -p "$2" || exit 2
  out=$(cd "$2" && pwd -P) || exit 2
  ticket=$(mktemp -d "${TMPDIR%/}/windmill-surfaces.XXXXXX") || exit 2
  label="com.imaginativeprompting.windmill-surfaces-${ticket##*.}"
  cp "$0" "$ticket/run.sh" || exit 2
  /bin/launchctl submit -l "$label" -o "$ticket/run.log" -e "$ticket/run.log" -- /usr/bin/env PATH="$PATH" /bin/bash "$ticket/run.sh" --run "$label" "$ticket" "$lane" "$diag" "$out" || exit 2
  echo "$ticket/DONE";exit 0
fi
shift
label=$1 ticket=$2 lane=$3 diag=$4 out=$5
step(){ shift 2; "$@"; }   # step <class> <title> <command…>: runs the command
run(){
  cd "$lane" || return 2
  local base="$lane/review/load-r12/roof-v6-comparison"
  local diagnostic=0 worker=0
  step stills "sample reflected draw, floor UV and runner photo" node tools/perf/opening-analysis/surface-trace.mjs "$base/public-1024" "$out/source" || diagnostic=3
  if [[ $diagnostic == 0 ]]; then
    step cpu "score the three frozen surface interventions" python3 tools/perf/opening-analysis/score-surfaces.py "$diag" "$out/source" && touch "$ticket/SAMPLES" || diagnostic=4
  fi
  step cpu "build two-view candidate on the frozen release" env WINDMILL_SHIP_ROOT="$base/ship" /bin/bash -ec '
    cd app
    npm run typecheck
    node node_modules/vite/bin/vite.js build --outDir "$1"
  ' bash "$out/candidate" || return 5
  step stills "capture water and runner reflected layers" node app/tools/opening-recipes.mjs "$out/candidate" "$out/recipes" water,runners-open || return 6
  step cpu-heavy "assemble both corrected public packets" /bin/bash -ec '
    /bin/cp -cR "$1/packets-1024" "$2/packets"
    node app/tools/build-openings.mjs "$2/candidate" "$2/recipes" "$2/packets" "$2/work" --update=water,runners-open
    node app/tools/install-openings.mjs "$2/candidate" "$2/packets"
  ' bash "$base" "$out" || return 7
  step stills "rescore water and runners with canonical mirror coverage" node app/tools/opening-proof/check.mjs "$base/control" "$out/candidate" "$out/colour" water,runners-open --appearance
  [[ -f $out/colour/report.json ]] || return 8
  step cpu "verify signed packet negotiation in local Workers runtime" python3 tools/perf/opening-analysis/local-worker.py "$out/candidate" "$ticket" > "$ticket/worker.log" 2>&1 || worker=9
  node tools/perf/check.mjs "$out/candidate" --profile phone-cdn --public-openings-only --browsers webkit --opening-breakdown --opening-tracks water,runners-open --out "$out/timing"
  [[ -s $out/timing/public-openings.json ]] || return 10
  ((diagnostic)) && return "$diagnostic"
  return "$worker"
}
if [[ ! -e $ticket/DONE ]];then run;code=$?;echo "$code" > "$ticket/DONE.tmp" && mv "$ticket/DONE.tmp" "$ticket/DONE";fi
/bin/launchctl remove "$label"
