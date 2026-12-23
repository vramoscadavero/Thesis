"""Select a reproducible random subset of Glint360k (layout: root/<identity>/<file>) as symlinks.

Same naming as the previous script: link name = <identity>_<file>, all in one folder (no shards).
Originals are never touched. Images already processed by OFIQ (basenames in --exclude-csv) are skipped,
and the selection continues with more identities until --n images are reached.
Output in --out-dir: images/ (symlinks), selected.txt (original paths), selection_meta.json
"""
import argparse, csv, glob, json, os, random, sys
from pathlib import Path


def done_names(patterns, key):
    names = set()
    for pat in patterns:
        for p in glob.glob(pat):
            with open(p, newline="") as f:
                head = f.readline()
                f.seek(0)
                delim = ";" if head.count(";") > head.count(",") else ","
                for row in csv.DictReader(f, delimiter=delim):
                    if row.get(key):
                        names.add(os.path.basename(row[key]))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/datasets/Glint360k", help="Glint360k root (read only)")
    ap.add_argument("--out-dir", required=True, help="output folder, must be outside --src")
    ap.add_argument("--n", type=int, default=50000, help="number of images to select")
    ap.add_argument("--per-id", type=int, default=1, help="max images per identity")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-csv", nargs="*", default=[], help="OFIQ CSVs already produced (globs)")
    ap.add_argument("--ofiq-key", default="Filename")
    a = ap.parse_args()

    root, out = Path(a.src).resolve(), Path(a.out_dir).resolve()
    if out == root or root in out.parents:
        sys.exit("ERROR: --out-dir must be outside --src (originals must not be touched)")

    done = done_names(a.exclude_csv, a.ofiq_key)
    print(f"already processed (from CSV): {len(done)} names")

    ids = sorted(os.listdir(root))
    print("identities:", len(ids))
    rng = random.Random(a.seed)
    rng.shuffle(ids)

    out.mkdir(parents=True, exist_ok=True)
    sel, skipped, used_ids = [], 0, 0
    for i in ids:
        if len(sel) >= a.n:
            break
        files = sorted(os.listdir(root / i))
        fresh = [f for f in files if f"{i}_{f}" not in done]
        skipped += len(files) - len(fresh)
        if not fresh:
            continue
        used_ids += 1
        for f in rng.sample(fresh, min(a.per_id, len(fresh), a.n - len(sel))):
            sel.append((i, f))

    if len(sel) < a.n:
        print(f"WARNING: only {len(sel)} images available, fewer than --n={a.n}")
    d = out / "images"
    d.mkdir(exist_ok=True)
    for i, f in sel:
        dst = d / f"{i}_{f}"
        if not os.path.lexists(dst):
            dst.symlink_to(root / i / f)
    with open(out / "selected.txt", "w") as fh:
        fh.write("\n".join(str(root / i / f) for i, f in sel) + "\n")
    meta = {"src": str(root), "n_requested": a.n, "n_selected": len(sel), "per_id": a.per_id, "seed": a.seed,
            "identities_used": used_ids, "already_done_names_seen": skipped}
    json.dump(meta, open(out / "selection_meta.json", "w"), indent=2)
    print(json.dumps(meta))
    if a.exclude_csv and skipped == 0:
        print("NOTE: no already-processed name matched; check that the CSV Filename basenames look like <identity>_<file>")


if __name__ == "__main__":
    main()