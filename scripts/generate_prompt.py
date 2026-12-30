import argparse
import json
from pathlib import Path

import polars as pl

from generate_thresholds import clean_df, read

DATASETS = ("cfd", "feret", "glint", "tono")
POSE_LEVELS = ("ok", "mild", "strong", "unknown")


# --------------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------------
def load_rules(path):
    """Read the rules. Accepts thresholds_v7.json (key 'final_rules') or a standalone rules file (key 'facts')."""
    doc = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    rules = doc.get("final_rules", doc)
    for key in ("facts", "pose", "priority"):
        if key not in rules:
            raise ValueError(f"{path}: no '{key}' found. Use thresholds_v7.json (it has 'final_rules').")
    names = [f["fact"] for f in rules["facts"]]
    unknown = [p for p in rules["priority"] if p not in names]
    if unknown:
        raise ValueError(f"priority lists facts that do not exist: {unknown}")
    for f in rules["facts"]:
        for phrase in (f["issue_phrase"], f.get("good_phrase")):
            if phrase and ('"' in phrase or "\\" in phrase):
                raise ValueError(f"phrase '{phrase}' of {f['fact']} contains a quote or backslash")
        if f["valid_pose"] not in ("any", "mild"):
            raise ValueError(f"{f['fact']}: valid_pose must be 'any' or 'mild'")
    return rules


def guess_dataset(paths):
    """Dataset name from the file paths (first match), or None."""
    text = " ".join(str(p).lower() for p in paths)
    hits = [d for d in DATASETS if d in text]
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------------------------
# Expressions (everything is vectorised: no Python loop over images)
# --------------------------------------------------------------------------------------------
def _json_list(col):
    """A List[str] column as a JSON string, e.g. ["a", "b"] (phrases never contain quotes: checked in load_rules)."""
    n = pl.col(col).list.len()
    return (pl.when(n == 0).then(pl.lit("[]"))
              .otherwise(pl.lit('["') + pl.col(col).list.join('", "') + pl.lit('"]')))


def _keep_nonempty(items, limit):
    """concat_list of strings ('' = not present) -> list without the empty ones, first `limit` items."""
    return (pl.concat_list(items)
              .list.eval(pl.element().filter(pl.element() != ""))
              .list.head(limit))


def build_prompt_expr(issues_col="issues_list", good_col="good_list"):
    rules = ("Describe a passport-style face photo in at most 2 fluent sentences (max 45 words, not a list of short "
             "fragments), using ONLY the facts below and mentioning every listed issue. Do not mention numbers, and do "
             "not infer identity, age, gender, emotion or any detail that is not listed. Do not add opinions or "
             "adjectives (such as calm, relaxed or composed). Do not name objects (such as glasses, hats or masks) "
             "unless they are listed.")
    no_issue = " No issues were found: say that no problems were detected among the checked aspects."
    n_i, n_g = pl.col(issues_col).list.len(), pl.col(good_col).list.len()
    issues = pl.when(n_i == 0).then(pl.lit("none")).otherwise(pl.col(issues_col).list.join("; "))
    good = pl.when(n_g == 0).then(pl.lit("none")).otherwise(pl.col(good_col).list.join("; "))
    extra = pl.when(n_i == 0).then(pl.lit(no_issue)).otherwise(pl.lit(""))
    return pl.lit(rules) + extra + pl.lit("\nIssues: ") + issues + pl.lit(".\nGood aspects: ") + good + pl.lit(".")


def generate(df, rules, dataset, max_issues=None, max_good=None, split="test", verbose=True):
    """df: cleaned OFIQ DataFrame (column 'Filename' + '*.scalar'). Returns a Polars DataFrame, one row per image."""
    max_issues = max_issues or rules.get("limits", {}).get("max_issues", 4)
    max_good = max_good or rules.get("limits", {}).get("max_good", 3)
    pose = rules["pose"]
    yaw = pl.col(pose["column"]) if pose["column"] in df.columns else pl.lit(None, dtype=pl.Float64)
    t_turned, t_strong = pose["levels"]["turned"], pose["levels"]["strongly_turned"]
    ph = pose["phrases"]

    level = (pl.when(yaw.is_null()).then(pl.lit("unknown"))
               .when(yaw < t_strong).then(pl.lit("strong"))
               .when(yaw < t_turned).then(pl.lit("mild"))
               .otherwise(pl.lit("ok")))
    df = df.with_columns(level.alias("pose_level"))
    lv = pl.col("pose_level")

    by_name = {f["fact"]: f for f in rules["facts"]}
    order = sorted(by_name, key=lambda n: rules["priority"].index(n) if n in rules["priority"] else len(rules["priority"]))

    used, skipped = [], {}
    issue_txt = [pl.when(lv == "strong").then(pl.lit(ph["strong_issue"]))
                   .when(lv == "mild").then(pl.lit(ph["mild_issue"])).otherwise(pl.lit(""))]
    issue_key = [pl.when(lv == "strong").then(pl.lit("pose_strong"))
                   .when(lv == "mild").then(pl.lit("pose_mild")).otherwise(pl.lit(""))]
    good_txt = [pl.when(lv == "ok").then(pl.lit(ph["ok_good"])).otherwise(pl.lit(""))]
    good_key = [pl.when(lv == "ok").then(pl.lit("pose_ok")).otherwise(pl.lit(""))]

    for name in order:
        f = by_name[name]
        if dataset not in f["datasets"]:
            skipped[name] = f"not valid on {dataset}"
            continue
        col = f["column"]
        if col not in df.columns:
            skipped[name] = f"column {col} missing"
            continue
        v, t = pl.col(col), f["threshold"]
        allowed = pl.lit(True) if f["valid_pose"] == "any" else lv.is_in(["ok", "mild"])
        fires = allowed & v.is_not_null() & (v < t)
        issue_txt.append(pl.when(fires).then(pl.lit(f["issue_phrase"])).otherwise(pl.lit("")))
        issue_key.append(pl.when(fires).then(pl.lit(name)).otherwise(pl.lit("")))
        if f.get("good_phrase"):
            fine = allowed & v.is_not_null() & (v >= t)
            good_txt.append(pl.when(fine).then(pl.lit(f["good_phrase"])).otherwise(pl.lit("")))
            good_key.append(pl.when(fine).then(pl.lit(name)).otherwise(pl.lit("")))
        used.append(name)

    out = df.select(
        pl.col("Filename").alias("path"),
        pl.col("Filename").cast(pl.Utf8).str.split("/").list.last().alias("file"),
        pl.lit(split).alias("split"),
        pl.lit(dataset).alias("dataset"),
        lv.alias("pose_level"),
        _keep_nonempty(issue_txt, max_issues).alias("issues_list"),
        _keep_nonempty(good_txt, max_good).alias("good_list"),
        _keep_nonempty(issue_key, max_issues).alias("issue_facts_l"),
        _keep_nonempty(good_key, max_good).alias("good_facts_l"),
    )
    out = out.with_columns(
        pl.col("issues_list").list.join("; ").alias("issues"),
        pl.col("good_list").list.join("; ").alias("good"),
    ).with_columns(
        pl.when(pl.col("issues") == "").then(pl.lit("none")).otherwise(pl.col("issues")).alias("issues"),
        pl.when(pl.col("good") == "").then(pl.lit("none")).otherwise(pl.col("good")).alias("good"),
        build_prompt_expr().alias("prompt"),
    )
    stats = {"used": used, "skipped": skipped, "n": out.height,
             "pose_levels": dict(out["pose_level"].value_counts().iter_rows()),
             "no_issues": float((out["issues_list"].list.len() == 0).mean()) if out.height else 0.0,
             "issue_freq": (out.select(pl.col("issue_facts_l").explode().alias("fact")).drop_nulls()
                               .group_by("fact").len().sort("len", descending=True)
                               .with_columns((pl.col("len") / max(out.height, 1)).alias("share")).to_dicts())}
    out = out.with_columns(_json_list("issues_list").alias("issues_list"),
                           _json_list("good_list").alias("good_list"),
                           _json_list("issue_facts_l").alias("issue_facts"),
                           _json_list("good_facts_l").alias("good_facts")).drop("issue_facts_l", "good_facts_l")
    out = out.select("path", "file", "split", "dataset", "issues", "good", "issues_list", "good_list",
                     "issue_facts", "good_facts", "pose_level", "prompt")
    if verbose:
        print_stats(stats, rules, dataset)
    return out


def print_stats(stats, rules, dataset):
    print(f"\ndataset: {dataset} | rules: {rules.get('meta', {}).get('version', '?')} | images: {stats['n']}")
    print("facts used   :", stats["used"])
    for name, why in stats["skipped"].items():
        print(f"fact skipped : {name} ({why})")
    print("pose levels  :", stats["pose_levels"])
    print(f"no issues    : {stats['no_issues']:.1%} of the prompts")
    print("issue shares :")
    for r in stats["issue_freq"]:
        print(f"   {r['fact']:<18}{r['share']:>7.1%}")


def generate_prompt(ofiq_paths, rules_path, dataset=None, out_csv=None, **kw):
    """Python entry point: read the OFIQ CSVs, build the prompts, optionally write the CSV, return a Polars DataFrame."""
    paths = [ofiq_paths] if isinstance(ofiq_paths, (str, Path)) else list(ofiq_paths)
    dataset = dataset or guess_dataset(paths)
    if dataset not in DATASETS:
        raise ValueError(f"cannot tell the dataset from the paths: pass dataset= one of {DATASETS}")
    rules = load_rules(rules_path)
    df = pl.concat([clean_df(read(p))[0] for p in paths], how="diagonal_relaxed")
    if "Filename" not in df.columns:
        raise KeyError(f"no 'Filename' column in the OFIQ csv. Columns: {df.columns[:8]} ...")
    out = generate(df, rules, dataset, **kw)
    if out_csv:
        out_csv = Path(out_csv).expanduser()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.write_csv(out_csv)
        print(f"\nwritten: {out_csv} ({out.height} rows)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ofiq", nargs="+", required=True, help="one or more OFIQ CSV files")
    ap.add_argument("--rules", "--soglie", required=True, dest="rules", help="thresholds_v7.json (with final_rules)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", choices=DATASETS, default=None, help="default: guessed from the file paths")
    ap.add_argument("--max-issues", type=int, default=None)
    ap.add_argument("--max-good", type=int, default=None)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    generate_prompt(a.ofiq, a.rules, a.dataset, a.out, max_issues=a.max_issues, max_good=a.max_good, split=a.split)


if __name__ == "__main__":
    main()