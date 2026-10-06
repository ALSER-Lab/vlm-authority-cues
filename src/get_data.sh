#!/usr/bin/env bash
# Download the brain tumor dataset of Cheng et al. (2015) from Figshare (CC BY 4.0,
# https://doi.org/10.6084/m9.figshare.1512427) into data/, then convert the slices
# to derived/images/*.png and rewrite derived/manifest.csv.
# derived/sample.csv (which images are in the study) is committed and not changed.
#
# Usage: bash src/get_data.sh      (~880 MB download)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
# Figshare file ids (article 1512427, version 8)
for pair in "1-766:3381290" "767-1532:3381296" "1533-2298:3381293" "2299-3064:3381302"; do
  part=${pair%%:*}; id=${pair##*:}
  zip=data/brainTumorDataPublic_$part.zip
  [ -f "$zip" ] || curl -fL --retry 3 -o "$zip" "https://ndownloader.figshare.com/files/$id"
  [ -d "data/brainTumorDataPublic_$part" ] || unzip -q "$zip" -d "data/brainTumorDataPublic_$part"
done
python src/export_images.py
echo "images in derived/images: $(ls derived/images | wc -l) (expected 3064)"
