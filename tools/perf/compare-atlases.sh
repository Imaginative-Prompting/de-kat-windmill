#!/bin/bash
# From lanes/load-r12: BAKE_SHA BAKE_DIST MAT_SHA MAT_DIST FRESH_OUT [ONE_INTERIOR]
set -u
if [[ ${1:-} != --run ]]; then
  if (( $# < 5 || $# > 6 )); then echo 'Expected BAKE_SHA BAKE_DIST MAT_SHA MAT_DIST NEW_OUTPUT [ONE_INTERIOR]' >&2; exit 2; fi
  lane=$(pwd -P)
  light=$(git rev-parse --verify "$1^{commit}") || exit 2
  engine=$(cd "$2" && pwd -P) || exit 2
  mat=$(git rev-parse --verify "$3^{commit}") || exit 2
  roof=$(cd "$4" && pwd -P) || exit 2
  git merge-base --is-ancestor "$mat" HEAD || { echo "Merge the signed material shader first" >&2; exit 2; }
  [[ ! -e $5 ]] || { echo "Use a fresh output directory" >&2; exit 2; }
  mkdir -p "$5" || exit 2
  out=$(cd "$5" && pwd -P) || exit 2
  ticket=$(mktemp -d "${TMPDIR%/}/windmill-atlases.XXXXXX") || exit 2
  label="com.imaginativeprompting.windmill-atlases-${ticket##*.}"
  cp "$0" "$ticket/run.sh" || exit 2
  /bin/launchctl submit -l "$label" -o "$ticket/run.log" -e "$ticket/run.log" -- /bin/bash "$ticket/run.sh" --run "$label" "$ticket" "$lane" "$out" "$light" "$engine" "$mat" "$roof" "${6:-}" || exit 2
  echo "$ticket/DONE"
  exit 0
fi
shift
label=$1 ticket=$2 lane=$3
shift 3
export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
if [[ ! -e $ticket/DONE ]]; then
  code=2
  if cd "$lane"; then
    node tools/perf/atlas-sweep.mjs "$@"
    code=$?
    [[ -s $1/atlas-report.md && -s $1/atlas-plan.json ]] || code=2
  fi
  echo "$code" > "$ticket/DONE.tmp" && mv "$ticket/DONE.tmp" "$ticket/DONE"
fi
/bin/launchctl remove "$label"
