#!/usr/bin/env bash
# LightGlue and hloc (Hierarchical-Localization), at the commits the tracking was done with, into local/track/vendor/
# where tools/track/learned.py and learned_pairs.py look for them. Both are Apache-2.0, except SuperPoint: its
# inference code (hloc's third_party/SuperGluePretrainedNetwork, LightGlue's superpoint.py) and its weights follow
# Magic Leap's own restrictive licence (https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE),
# as LightGlue's README says. Nothing of theirs is in this repository; read that licence before using SuperPoint.
#   tools/track/setup-vendor.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
vendor=local/track/vendor
mkdir -p "$vendor"
fetch() {  # fetch <dir> <url> <commit>
  local dir=$vendor/$1
  if [[ ! -d $dir/.git ]]; then git clone --quiet "$2" "$dir"; fi
  git -C "$dir" fetch --quiet origin
  git -C "$dir" checkout --quiet "$3"
  echo "$1 at $(git -C "$dir" rev-parse --short HEAD)"
}
fetch LightGlue https://github.com/cvg/LightGlue.git 5a650c444718caffc2669dc0094cde908f42dd73
fetch Hierarchical-Localization https://github.com/cvg/Hierarchical-Localization.git c13273bd0ecc2917a35910fd843712a1c6243193
# hloc's SuperPoint extractor loads Magic Leap's SuperGluePretrainedNetwork from this submodule (only this one is needed).
git -C "$vendor/Hierarchical-Localization" submodule update --quiet --init third_party/SuperGluePretrainedNetwork
echo "SuperGluePretrainedNetwork at $(git -C "$vendor/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork" rev-parse --short HEAD)"
