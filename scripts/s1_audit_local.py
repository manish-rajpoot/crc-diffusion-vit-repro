"""S1 audit of local CRCHistoPhenotypes copies (metadata + hashes only)."""
import hashlib, re, sys, collections, json
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
cls = ["epithelial", "fibroblast", "inflammatory", "others"]
pat = re.compile(r"^img(\d+)_(\d+)\.jpe?g$")


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


info = {}
for D in ("complete", "small"):
    for s in ("train", "test"):
        for c in cls:
            for p in (root / f"Biomedical_{D}" / s / c).iterdir():
                m = pat.match(p.name)
                info[(D, s, c, p.name)] = dict(img=int(m.group(1)) if m else None, nuc=int(m.group(2)) if m else None)

out = {}
for D in ("complete", "small"):
    for s in ("train", "test"):
        sizes = collections.Counter(); modes = collections.Counter(); imgids = collections.defaultdict(set)
        bad = 0
        for (d, ss, c, n), v in info.items():
            if d == D and ss == s:
                if v["img"] is None: bad += 1
                else: imgids[c].add(v["img"])
        out[f"{D}/{s}"] = dict(unparsed=bad, n_src_images={c: len(v) for c, v in imgids.items()},
                                all_ids=sorted(set().union(*imgids.values())))
        # sizes on a sample (all files for small, every 50th for complete)
        files = [(c, n) for (d, ss, c, n) in info if d == D and ss == s]
        step = 1 if D == "small" else 50
        for c, n in files[::step]:
            with Image.open(root / f"Biomedical_{D}" / s / c / n) as im:
                sizes[im.size] += 1; modes[im.mode] += 1
        out[f"{D}/{s}"]["sizes"] = {str(k): v for k, v in sizes.items()}
        out[f"{D}/{s}"]["modes"] = dict(modes)

# train/test overlap by source image id and by file hash
for D in ("complete", "small"):
    tr = set(out[f"{D}/train"]["all_ids"]); te = set(out[f"{D}/test"]["all_ids"])
    out[f"{D}/overlap_src_ids_train_test"] = sorted(tr & te)
    h = {}
    for s in ("train", "test"):
        h[s] = collections.defaultdict(list)
        for (d, ss, c, n) in info:
            if d == D and ss == s:
                h[s][md5(root / f"Biomedical_{D}" / s / c / n)].append(f"{s}/{c}/{n}")
    out[f"{D}/dup_hash_within_train"] = sum(len(v) - 1 for v in h["train"].values() if len(v) > 1)
    out[f"{D}/dup_hash_within_test"] = sum(len(v) - 1 for v in h["test"].values() if len(v) > 1)
    out[f"{D}/dup_hash_train_vs_test"] = len(set(h["train"]) & set(h["test"]))
    out[f"{D}/_hashes"] = {s: {k: v[0] for k, v in h[s].items()} for s in h}

# small vs complete
ch = {s: set(out["complete/_hashes"][s]) for s in ("train", "test")}
sh = {s: out["small/_hashes"][s] for s in ("train", "test")}
for s in ("train", "test"):
    same = sum(1 for k in sh[s] if k in ch[s])
    cross = sum(1 for k in sh[s] if k in ch["test" if s == "train" else "train"])
    out[f"small_{s}_files_byte_identical_in_complete_same_split"] = f"{same}/{len(sh[s])}"
    out[f"small_{s}_files_byte_identical_in_complete_other_split"] = f"{cross}/{len(sh[s])}"
# name-based check
names_c = {(s, c, n) for (d, s, c, n) in info if d == "complete"}
for s in ("train", "test"):
    k = [(ss, c, n) for (d, ss, c, n) in info if d == "small" and ss == s]
    out[f"small_{s}_names_in_complete"] = f"{sum(x in names_c for x in k)}/{len(k)}"
# source ids of small
for s in ("train", "test"):
    sid = set(out[f"small/{s}"]["all_ids"]); cid = set(out[f"complete/{s}"]["all_ids"])
    out[f"small_{s}_src_ids_subset_of_complete"] = sid <= cid
for k in list(out):
    if k.endswith("_hashes"): del out[k]
for k in ("complete/train", "complete/test", "small/train", "small/test"):
    ids = out[k].pop("all_ids"); out[k]["src_id_range"] = [min(ids), max(ids)]; out[k]["n_unique_src_ids"] = len(ids)
print(json.dumps(out, indent=1))
