#!/bin/bash
# From the repo root (macOS: detaches through launchctl): bash tools/perf/opening-analysis/run.sh COMPARISON FROZEN_CODE MARKER_COMMIT FRESH_OUTPUT
set -u
if [[ ${1:-} != --run ]]; then
  [[ $# == 4 && -d $1/public-1024 && ! -e $4 ]] || exit 2
  lane=$(pwd -P)
  base=$(cd "$1" && pwd -P) || exit 2
  frozen=$(git rev-parse --verify "$2^{commit}") || exit 2
  marks=$(git rev-parse --verify "$3^{commit}") || exit 2
  mkdir -p "$4" || exit 2
  out=$(cd "$4" && pwd -P) || exit 2
  ticket=$(mktemp -d "${TMPDIR%/}/windmill-analysis.XXXXXX") || exit 2
  label="com.imaginativeprompting.windmill-analysis-${ticket##*.}"
  cp "$0" "$ticket/run.sh" || exit 2
  /bin/launchctl submit -l "$label" -o "$ticket/run.log" -e "$ticket/run.log" -- /usr/bin/env PATH="$PATH" /bin/bash "$ticket/run.sh" --run "$label" "$ticket" "$lane" "$base" "$frozen" "$marks" "$out" || exit 2
  echo "$ticket/DONE"
  exit 0
fi
shift
label=$1 ticket=$2 lane=$3 base=$4 frozen=$5 marks=$6 out=$7
toolsdir=tools/perf/opening-analysis
step(){ shift 2; "$@"; }   # step <class> <title> <command…>: runs the command
clock_routes(){
  local name=$1 dist=$2; shift 2
  node tools/perf/check.mjs "$dist" \
    --profile phone-cdn --browsers webkit --public-openings-only --opening-breakdown --opening-tracks "$routes" --out "$out/$name" "$@"
  local status=$?
  [[ $status -le 1 && -s $out/$name/public-openings.json ]]
}
run(){
  cd "$lane" || return 2
  routes=$(node -e 'const fs=require("node:fs");console.log(JSON.parse(fs.readFileSync(process.argv[1])).rows.filter(r=>!r.pass).map(r=>r.id).join(","))' "$base/timing-1024/public-openings.json") || return 2
  [[ -n $routes ]] || return 2
  step cpu "same-look failing block crops" python3 "$toolsdir/crops.py" "$base" "$out" || return 3
  step cpu-heavy "opening byte breakdown and lossless encoding trials" node "$toolsdir/bytes.mjs" "$base" "$out" "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/local/release/release-11" || return 4
  clock_routes edge "$base/public-1024" || return 5
  step stills "reflection and runner shader controls" node app/tools/opening-proof/check.mjs "$base/control" "$base/public-1024" "$out/controls" water,runners-open --explain-blocks
  [[ -s $out/controls/runners-open/final-without-lightmap.png && -s $out/controls/water/final-without-mirror.png ]] || return 6
  step cpu-heavy "camera chunk attribution and marked frozen build" python3 "$toolsdir/prepare.py" "$base" "$out" "$ticket" "$frozen" "$marks" || return 7
  clock_routes phases "$out/instrumented" --opening-uploads submit || return 8
  clock_routes fenced "$out/instrumented" --opening-uploads fenced || return 9
  step cpu-heavy "opening clocks and appearance analysis" python3 "$toolsdir/report.py" "$base" "$out" || return 10
}
if [[ ! -e $ticket/DONE ]]; then
  run
  code=$?
  echo "$code" > "$ticket/DONE.tmp" && mv "$ticket/DONE.tmp" "$ticket/DONE"
fi
/bin/launchctl remove "$label"
