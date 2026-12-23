"""List COCO image URLs that carry an LVIS annotation of UrbanCars' co-occurring objects."""

import json, sys

ids = {445, 1019, 1026, 766, 1112, 80, 569, 943}
urls = set()
for split in ("train", "val"):
    d = json.load(open(f"{sys.argv[1]}/lvis_v1_{split}.json"))
    need = {a["image_id"] for a in d["annotations"] if a["category_id"] in ids}
    names = {c["id"]: c["name"] for c in d["categories"] if c["id"] in ids}
    print(split, names, len(need), file=sys.stderr)
    urls |= {im["coco_url"] for im in d["images"] if im["id"] in need}
print("\n".join(sorted(urls)))
