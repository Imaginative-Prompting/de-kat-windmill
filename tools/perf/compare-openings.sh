#!/bin/bash
# From lanes/load-r12:
# bash tools/perf/compare-openings.sh LIGHT_COMMIT LIGHT_DIST MAT_COMMIT MAT_DIST NEW_OUTPUT [ATLAS_PLAN_JSON]
# Rebuild the selected interior tiers and run all public timings, colours and movies.
set -u
if [[ ${1:-} != --run ]]; then
  if (( $# < 5 || $# > 6 )); then
    echo 'Expected LIGHT_COMMIT LIGHT_DIST MAT_COMMIT MAT_DIST NEW_OUTPUT [ATLAS_PLAN_JSON]' >&2
    exit 2
  fi
  lane=$(pwd -P)
  light=$(git rev-parse --verify "$1^{commit}") || exit 2
  engine=$(cd "$2" && pwd -P) || exit 2
  mat=$(git rev-parse --verify "$3^{commit}") || exit 2
  roof=$(cd "$4" && pwd -P) || exit 2
  for revision in "$light" "$mat"; do git merge-base --is-ancestor "$revision" HEAD || { echo "Merge $revision into this lane before building." >&2; exit 2; }; done
  if [[ -e $5 ]]; then echo "Use a fresh output directory." >&2; exit 2; fi
  selection=
  if [[ -n ${6:-} ]]; then
    selection=$(cd "$(dirname "$6")" && pwd -P)/$(basename "$6")
    [[ -f $selection ]] || exit 2
  fi
  mkdir -p "$5" || exit 2
  out=$(cd "$5" && pwd -P) || exit 2
  ticket=$(mktemp -d "${TMPDIR%/}/windmill-openings.XXXXXX") || exit 2
  label="com.imaginativeprompting.windmill-openings-${ticket##*.}"
  cp "$0" "$ticket/runner.sh" || exit 2
  /bin/launchctl submit -l "$label" -o "$ticket/run.log" -e "$ticket/run.log" -- /bin/bash "$ticket/runner.sh" --run "$label" "$ticket" "$lane" "$light" "$engine" "$mat" "$roof" "$out" "$selection" || exit 2
  echo "$ticket/DONE"
  exit 0
fi

shift
label=$1 ticket=$2 lane=$3 light=$4 engine=$5 mat=$6 roof=$7 out=$8 selection=$9
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
q="../../../pipelines/lyric-video/tools/gpu.py"
assets(){ local estimate=1; [[ $1 == pack ]] && estimate=4; python3 "$q" run --class cpu-heavy --mac --est "$estimate" --who the load work --label "windmill release opening $1" -- node tools/perf/opening-release.mjs "$1" "$out" "$light" "$engine" "$mat" "$roof" "$selection"; }
stills(){ local title=$1; shift; python3 "$q" run --class stills --mac --est 2 --who the load work --label "windmill $title" -- node "$@"; }
measure(){ local title=$1 estimate=$2; shift 2; python3 "$q" run --class cpu --mac --timing --est "$estimate" --who the load work --label "windmill $title" -- node tools/perf/check.mjs "$@"; }

run_checks() {
  cd "$lane" || return 2
  assets prepare || return 2
  touch "$ticket/PREPARED"
  stills "capture twelve canonical opening material sets" app/tools/opening-recipes.mjs "$out/base" "$out/recipes" || return 3
  assets pack || return 4
  touch "$ticket/ASSEMBLED"
  local failures=0 group dir code
  local groups=(water,runners-open,drive-loop dyke,stage-ring,tail red-room,kapperij,shaft-up cap-orbit,between-cogs,under-stone-wheel)
  measure "twelve cold public links" 1.2 "$out/public-final" --profile phone-cdn --browsers webkit --public-openings-only --out "$out/timing-final"
  code=$?; echo "$code" > "$ticket/TIMING-final"
  [[ -s "$out/timing-final/public-openings.json" ]] || return 5
  ((code)) && failures=1
  # A single stream lasts about 90 s. Submit one route at a time immediately
  # after the cold-link check, then release the timing window for the colour work.
  local route
  for group in "${groups[@]}"; do
    for route in ${group//,/ }; do
      dir="$out/stream/$route"
      measure "silent 30 fps refinement $route" 2 "$out/public-final" --profile phone-cdn --browsers webkit --opening-stream --opening-tracks "$route" --out "$dir"
      code=$?; echo "$code" > "$ticket/STREAM-$route"
      [[ -s "$dir/stream.json" ]] || return 7
      ((code)) && failures=1
    done
  done
  for group in "${groups[@]}"; do
    dir="$out/colour-final/$group"
    stills "first vs final colour $group" app/tools/opening-proof/check.mjs "$out/control" "$out/public-final" "$dir" "$group" --appearance --independent-repeat
    code=$?; echo "$code" > "$ticket/COLOUR-final-$group"
    [[ -s "$dir/report.json" ]] || return 6
    ((code)) && failures=1
  done
  node tools/perf/opening-final-report.mjs "$out" || failures=1
  [[ -s "$out/release-report.md" ]] || return 8
  return "$failures"
}
if [[ ! -e $ticket/DONE ]]; then
  run_checks
  code=$?
  echo "$code" > "$ticket/DONE.tmp" && mv "$ticket/DONE.tmp" "$ticket/DONE"
fi
/bin/launchctl remove "$label"
