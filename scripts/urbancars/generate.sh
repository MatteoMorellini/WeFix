#!/bin/bash
# Generate UrbanCars (Li et al., CVPR 2023) with the official Whac-A-Mole generator.
# The images have no public copy, so they are composed from Stanford Cars, LVIS/COCO
# and Places365. Run the four stages in order, from the repository root:
#
#   bash scripts/urbancars/generate.sh download   # about 25 GB of sources
#   bash scripts/urbancars/generate.sh env        # Python 3.10 + detectron2; needs CUDA and uv
#   bash scripts/urbancars/generate.sh masks      # GPU; car masks with MaskFormer
#   bash scripts/urbancars/generate.sh generate   # writes data/urbancars
#
# SRC holds the sources and can be deleted at the end. The official generator is
# unchanged; only the masks of the cars it draws are computed.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(realpath -m "${SRC:-data/urbancars_sources}")
OUT=$(realpath -m "${OUT:-data/urbancars}")
WAM=$SRC/whac_a_mole
KAGGLE=https://www.kaggle.com/api/v1/datasets/download

case "${1:?download, env, masks or generate}" in
download)
  mkdir -p "$SRC"
  [ -d "$WAM" ] || git clone --depth 1 https://github.com/facebookresearch/Whac-A-Mole.git "$WAM"
  [ -d "$WAM/create_datasets/urbancars/maskformer" ] ||
    git clone -q https://github.com/facebookresearch/MaskFormer.git "$WAM/create_datasets/urbancars/maskformer"
  mkdir -p "$SRC"/{places,lvis,weights,coco/train2017,coco/val2017,stanford_cars,gen/data/stanford_cars/mask}
  cd "$SRC/stanford_cars"
  [ -f archive.zip ] || curl -sL --retry 3 -o archive.zip "$KAGGLE/eduardo4jesus/stanford-cars-dataset"
  [ -d cars_train ] || unzip -q archive.zip
  [ -f cars_test_annos_withlabels.mat ] || curl -sL -o cars_test_annos_withlabels.mat \
    "$KAGGLE/rickyyyyyyy/torchvision-stanford-cars/stanford_cars%2Fcars_test_annos_withlabels.mat"
  echo "b0a2b23655a3edd16d84508592a98d10  cars_test_annos_withlabels.mat" | md5sum -c
  cd "$SRC"
  wget -q -c https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip -O lvis/lvis_v1_train.json.zip
  wget -q -c https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip -O lvis/lvis_v1_val.json.zip
  (cd lvis && unzip -o -q lvis_v1_train.json.zip && unzip -o -q lvis_v1_val.json.zip)
  wget -q -c https://dl.fbaipublicfiles.com/maskformer/panoptic-coco/maskformer_panoptic_swin_large_IN21k_384_bs64_554k/model_final_7505c4.pkl \
    -O weights/maskformer_panoptic_swin_large.pkl
  python3 -I "$HERE/coco_urls.py" lvis > coco_urls.txt
  (cd coco && xargs -P 16 -n 1 sh -c 'f=$(echo $0 | cut -d/ -f4-5); [ -s $f ] || curl -s --retry 5 -o $f $0' < ../coco_urls.txt)
  wget -q -c http://data.csail.mit.edu/places/places365/places365standard_easyformat.tar -O places/places365standard_easyformat.tar
  classes="alley street downtown crosswalk gas_station garage-outdoor driveway desert_road field_road forest_road"
  (cd places && tar -xf places365standard_easyformat.tar $(for c in $classes; do
    echo "places365_standard/train/$c places365_standard/val/$c"; done))
  cd "$SRC/gen/data"
  ln -sfn ../../lvis lvis; ln -sfn ../../coco coco; ln -sfn ../../places/places365_standard places
  cd stanford_cars
  ln -sfn ../../../stanford_cars/cars_train/cars_train cars_train
  ln -sfn ../../../stanford_cars/cars_test/cars_test cars_test
  ln -sfn ../../../stanford_cars/car_devkit/devkit devkit
  ln -sfn ../../../stanford_cars/cars_test_annos_withlabels.mat .
  ln -sfn "$SRC/gen/data" "$WAM/data"
  mkdir -p "$WAM/exp/weights"
  ln -sfn "$SRC/weights/maskformer_panoptic_swin_large.pkl" "$WAM/exp/weights/maskformer_panoptic_swin_large.pkl"
  ;;
env)
  cd "$SRC/gen"
  [ -d venv ] || uv venv --python 3.10 venv
  source venv/bin/activate
  uv pip install "torch==2.1.2" "torchvision==0.16.2" --index-url https://download.pytorch.org/whl/cu121
  uv pip install "numpy<2" opencv-python-headless scikit-image scipy lvis pycocotools tqdm \
    "timm==0.6.13" "setuptools<70" wheel ninja fvcore iopath cloudpickle
  export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4
  CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")") uv pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/detectron2.git"
  ;;
masks)
  source "$SRC/gen/venv/bin/activate"
  cp "$HERE/predict_masks_subset.py" "$WAM/"
  cd "$WAM"
  PYTHONPATH=.:create_datasets/urbancars/maskformer python -u predict_masks_subset.py --splits val test
  PYTHONPATH=.:create_datasets/urbancars/maskformer python -u predict_masks_subset.py --splits val test --relaxed
  PYTHONPATH=.:create_datasets/urbancars/maskformer python -u predict_masks_subset.py --splits train val test --relaxed --any-category
  python "$HERE/grabcut_mask.py" train 01052.jpg  # MaskFormer finds no segment
  ;;
generate)
  source "$SRC/gen/venv/bin/activate"
  cd "$WAM"
  for split in train val test; do
    PYTHONPATH=. python -u create_datasets/urbancars/gen_urbancars.py --split "$split" --gen_data_dir "$OUT"
  done
  python - "$SRC" "$WAM" "$OUT" <<'EOF'
import json, sys
import scipy.io as sio
src, wam, out = sys.argv[1:]
names = sio.loadmat(f"{src}/stanford_cars/car_devkit/devkit/cars_meta.mat", squeeze_me=True)["class_names"].tolist()
body = json.load(open(f"{wam}/create_datasets/urbancars/metadata/stanford_cars/body_type.json"))
json.dump([{"name": n, "body_type": b} for n, b in zip(names, body, strict=True)],
          open(f"{out}/car_models.json", "w"), indent=1)
EOF
  ;;
esac
