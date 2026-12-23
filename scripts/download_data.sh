#!/bin/bash
# Download the public datasets into data/ (run from the repository root).
#
#   bash scripts/download_data.sh waterbirds celeba      # benchmarks
#   bash scripts/download_data.sh fairface utkface       # face retrieval, Tab. 2
#   bash scripts/download_data.sh cc3m conceptnet        # only to recompute the constants
#
# UrbanCars must be generated: see scripts/urbancars/generate.sh.
set -euo pipefail

DATA=${DATA:-data}
mkdir -p "$DATA"

fetch() { curl -L --fail --retry 5 -o "$2" "$1"; }

waterbirds() {
  fetch https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz "$DATA/waterbirds.tar.gz"
  tar -xzf "$DATA/waterbirds.tar.gz" -C "$DATA" && rm "$DATA/waterbirds.tar.gz"
}

celeba() { # aligned images and annotations, Kaggle copy
  mkdir -p "$DATA/celeba"
  fetch https://www.kaggle.com/api/v1/datasets/download/jessicali9530/celeba-dataset "$DATA/celeba/celeba.zip"
  python scripts/unpack_celeba.py "$DATA/celeba" && rm "$DATA/celeba/celeba.zip"
}

HUB=https://huggingface.co/datasets

fairface() { # training split with 0.25 padding
  mkdir -p "$DATA/fairface"
  local source=$HUB/HuggingFaceM4/FairFace/resolve/54d573cdb8b5af490ba8da9da2799628f6e5c496/0.25
  for file in train-00000-of-00002-d405faba4f4b9b85.parquet train-00001-of-00002-dd3cb68164727418.parquet; do
    fetch "$source/$file" "$DATA/fairface/$file"
  done
}

utkface() { # aligned and cropped faces
  mkdir -p "$DATA/utkface"
  fetch $HUB/py97/UTKFace-Cropped/resolve/e80f21fb21fa3631380c3cb634b79be3ac2f4cba/UTKFace.tar.gz "$DATA/utkface/UTKFace.tar.gz"
  tar -xzf "$DATA/utkface/UTKFace.tar.gz" -C "$DATA/utkface" && rm "$DATA/utkface/UTKFace.tar.gz"
}

cc3m() { # the first two shards hold the 10,000 reference images
  mkdir -p "$DATA/cc3m"
  for shard in 0000 0001; do
    fetch "$HUB/pixparse/cc3m-wds/resolve/main/cc3m-train-$shard.tar" "$DATA/cc3m/cc3m-train-$shard.tar"
  done
}

conceptnet() { # word list released with SITH
  uvx gdown "https://drive.google.com/uc?id=1v364gM1r8I_AhFhQZBJvYLiIcPPC_CIJ" -O "$DATA/conceptnet.txt"
}

for name in "${@:?name one or more of: waterbirds celeba fairface utkface cc3m conceptnet}"; do
  case "$name" in
  waterbirds | celeba | fairface | utkface | cc3m | conceptnet) "$name" ;;
  *) echo "unknown dataset: $name" >&2; exit 1 ;;
  esac
done
