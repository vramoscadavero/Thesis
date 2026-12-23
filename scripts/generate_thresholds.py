import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import polars as pl

PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)

UQS_COL = "UnifiedQualityScore.scalar"

# FERET components whose NATIVE value is used for the thresholds.
FERET_NATIVE = ["BackgroundUniformity", "LuminanceMean", "LuminanceVariance", "DynamicRange", "NoCompressionArtifacts"]

# How to read the native value. Derived from the native -> scalar mappings of the OFIQ Public Report V1.2
# (the same formulas used in genera_soglie.py). Check LuminanceVariance against the report before relying on it.
DIRECTION = {
    "BackgroundUniformity": "high_is_worse",   # scalar = 190 * (1 - sigmoid(q, 10, 100)): decreasing in q
    "LuminanceMean": "two_sided",              # bump-shaped mapping: too dark and too bright are both penalised
    "LuminanceVariance": "two_sided",          # sin(...) mapping: rises, peaks, then falls
    "DynamicRange": "low_is_worse",            # scalar = 12.5 * q: increasing in q
    "NoCompressionArtifacts": "low_is_worse",  # increasing sigmoid
}

# TONO rules: (folders that contain the defect, component expected to see it).
# Several folders in one rule -> their images are pooled and ONE shared threshold is chosen.
# Folder meanings are still to be confirmed with the tutor.
TONO_RULES = [
    (["sun"],       "EyesVisible"),
    (["light"],     "OverExposure"),
    (["oof"],       "Sharpness"),
    (["cap"],       "NoHeadCoverings"),
    (["ce", "ceg"], "EyesOpen"),
    (["sm"],        "MouthClosed"),
    (["sm"],        "ExpressionNeutrality"),
    (["expos"],     "LuminanceMean"),
    (["expos"],     "UnderExposure"),
    (["expos"],     "OverExposure"),
    (["sat"],       "NaturalColour"),
    (["zoom"],      "MarginAbove"),
]
# CFD also contains non-neutral expressions: for these components only NEUTRAL CFD images are clean negatives.
EXPRESSION_COMPONENTS = {"MouthClosed", "ExpressionNeutrality"}
TONO_GRID = range(1, 101)   # candidate thresholds t for the rule  scalar < t
TONO_MIN_POS = 20           # fewer valid samples -> no_data
TONO_WEAK_J = 0.3           # best Youden J below this -> no_signal
TONO_TIE_TOL = 0.005        # thresholds whose J is within this of the best are "tied": take the middle one
COVERAGE_LOW, COVERAGE_HIGH = 0.02, 0.30   # a fact should fire on roughly 2-30% of a dataset ("neither always nor never")
# FERET file names carry the pose code (e.g. 00266_940128_pl.png). Standard FERET meaning (confirm with dvd1_recordings.csv):
# fa/fb frontal, ql/qr quarter left/right, hl/hr half left/right, pl/pr profile, ra/rb/rc random/other poses.
FERET_POSE_GROUP = {"fa": "frontal", "fb": "frontal", "ql": "quarter", "qr": "quarter",
                    "hl": "half", "hr": "half", "pl": "profile", "pr": "profile",
                    "ra": "other", "rb": "other", "rc": "other"}
POSE_GROUPS = ("frontal", "quarter", "half", "profile")
POSE_SHIFT_MAX = 10      # a component is pose-robust if its median moves less than this (scalar points) vs frontal
POSE_NULL_MAX = 0.05     # ... and fails (null / -1) on less than 5% of the profile images
# CFD expression labels used as ground truth: component -> (positive labels, negative labels, thresholds to show)
# CFD codes: N neutral, HC happy closed mouth, HO happy open mouth, A angry, F fearful.
CFD_EXPR_CHECKS = {
    "MouthClosed":          (["HO"], ["N", "HC"], (50, 60, 70, 80, 85, 90, 96)),
    "ExpressionNeutrality": (["A", "F", "HC", "HO"], ["N"], (30, 40, 50, 60, 70, 80, 88)),
}
REFERENCE_T = (50, 70, 80, 90, 100)   # TPR/FPR is also stored at these thresholds, for manual comparison


# --------------------------------------------------------------------------------------------
# Reading and cleaning
# --------------------------------------------------------------------------------------------
def read(path, sep=None):
    """Read an OFIQ CSV. If sep is None it is detected from the header line (';' or ',')."""
    path = Path(path).expanduser()
    if sep is None:
        with open(path, encoding="utf-8") as f:
            head = f.readline()
        sep = ";" if head.count(";") > head.count(",") else ","
    return pl.read_csv(path, separator=sep, infer_schema_length=None)


def clean_df(df):
    """Return (clean DataFrame, table with the number of -1 per component). No row is dropped.

    1. every .native / .scalar column becomes Float64 (text that cannot be converted -> null), NaN -> null
    2. count the -1 values (OFIQ error code) BEFORE removing them
    3. a .scalar outside 0-100 (this includes -1) becomes null; the native of the same component becomes null too
    """
    num = [c for c in df.columns if c.endswith((".native", ".scalar"))]
    scal = [c for c in num if c.endswith(".scalar")]

    df = df.with_columns(pl.col(num).cast(pl.Float64, strict=False).fill_nan(None))

    errors = (df.select([(pl.col(c) == -1).sum().alias(c.removesuffix(".scalar")) for c in scal])
                .transpose(include_header=True, column_names=["n_errors"])
                .rename({"column": "component"}))

    exprs = []
    for c in scal:
        base = c.removesuffix(".scalar")
        ok = pl.col(c).is_between(0, 100).fill_null(False)
        exprs.append(pl.when(ok).then(pl.col(c)).alias(c))
        if f"{base}.native" in df.columns:
            exprs.append(pl.when(ok).then(pl.col(f"{base}.native")).alias(f"{base}.native"))
    return df.with_columns(exprs), errors


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------
def get_percentiles(values, pcts=PERCENTILES):
    """Percentiles of a Polars Series (or list), ignoring null and NaN. Returns {'p5': value, ...}.
    If nothing is left, every value is None (so an all-null column does not crash)."""
    x = pl.Series(values, dtype=pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    if x.size == 0:
        return {f"p{p}": None for p in pcts}
    return {f"p{p}": float(np.percentile(x, p)) for p in pcts}


def summarise(values, pcts=PERCENTILES):
    """Count, missing values, min, max, mean and percentiles of one column."""
    s = pl.Series(values, dtype=pl.Float64, strict=False)
    valid = s.drop_nulls().drop_nans()
    out = {"n_valid": int(valid.len()), "n_missing": int(s.len() - valid.len())}
    if valid.len():
        out.update(min=float(valid.min()), max=float(valid.max()), mean=float(valid.mean()))
    out["percentiles"] = get_percentiles(valid, pcts)
    return out


def uqs_thresholds(frames):
    """UQS distribution pooled over all datasets, plus the same statistics per dataset.

    Pooled is the default choice: CFD alone is a clean, homogeneous studio dataset, so its
    percentiles would be too optimistic. Caveat: the pooled distribution is dominated by the
    largest dataset, which is why the per-dataset values are stored as well."""
    per_dataset = {name: summarise(df[UQS_COL]) for name, df in frames.items() if UQS_COL in df.columns}
    pooled = pl.concat([df[UQS_COL] for df in frames.values() if UQS_COL in df.columns])
    return {"column": UQS_COL, "pooled": summarise(pooled), "per_dataset": per_dataset}


def feret_native_thresholds(feret):
    out = {}
    for comp in FERET_NATIVE:
        col = f"{comp}.native"
        if col not in feret.columns:
            out[comp] = {"column": col, "status": "missing_column"}
            continue
        out[comp] = {"column": col, "direction": DIRECTION[comp], **summarise(feret[col])}
    return out


def glint_pose_thresholds(glint):
    out = {}
    for col in [c for c in glint.columns if c.startswith("HeadPose") and c.endswith(".native")]:
        out[col.removesuffix(".native")] = {
            "column": col, "unit": "degrees",
            "signed": summarise(glint[col]),
            "absolute": summarise(glint[col].abs()),
        }
    return out


def feret_rest_thresholds(feret):
    """Every .scalar column that is not UQS, not pose and not one of the FERET native components."""
    skip = {UQS_COL} | {f"{c}.scalar" for c in FERET_NATIVE}
    cols = [c for c in feret.columns if c.endswith(".scalar") and c not in skip and not c.startswith("HeadPose")]
    return {c.removesuffix(".scalar"): {"column": c, **summarise(feret[c])} for c in cols}


# --------------------------------------------------------------------------------------------
# TONO: thresholds calibrated on known defects
# --------------------------------------------------------------------------------------------
def load_tono(tono_dir):
    """Concatenate the per-folder TONO CSVs; column 'folder' = defect folder name."""
    frames = []
    for p in sorted(Path(tono_dir).expanduser().glob("ofiq_*.csv")):
        if p.stem == "ofiq_tono_completo":
            continue                                    # the merged file would duplicate every row
        df, _ = clean_df(read(p))
        frames.append(df.with_columns(pl.lit(p.stem.removeprefix("ofiq_")).alias("folder")))
    if not frames:
        raise FileNotFoundError(f"no ofiq_*.csv in {tono_dir}")
    return pl.concat(frames, how="diagonal_relaxed")


def _stem(expr):
    """File name without folders and extension, so 'a/b/img01.png' and 'img01.jpg' match."""
    return expr.cast(pl.Utf8).str.replace(r"^.*[\\/]", "").str.replace(r"\.[^.]*$", "")


def cfd_labels(cfd, meta_path, meta_key, ofiq_key, col):
    """CFD rows + column '_expr' (the metadata label, null if the file is not in the metadata).
    Rows are joined on the file-name stem: metadata[meta_key] <-> ofiq csv[ofiq_key]."""
    meta = read(meta_path)
    for c in (meta_key, col):
        if c not in meta.columns:
            raise KeyError(f"metadata has no column '{c}'. Columns: {meta.columns}")
    if ofiq_key not in cfd.columns:
        raise KeyError(f"OFIQ csv has no column '{ofiq_key}'. Columns: {cfd.columns[:8]} ...")
    meta = (meta.select(_stem(pl.col(meta_key)).alias("_k"), pl.col(col).cast(pl.Utf8).str.strip_chars().alias("_expr"))
                .unique(subset="_k", keep="first"))
    joined = cfd.with_columns(_stem(pl.col(ofiq_key)).alias("_k")).join(meta, on="_k", how="left").drop("_k")
    matched = joined["_expr"].drop_nulls().len()
    if matched == 0:
        raise ValueError("no CFD row matched the metadata: check --meta-key / --ofiq-key")
    return joined


def neutral_subset(cfd, meta_path, meta_key, ofiq_key, col, values):
    """Keep only the CFD rows whose metadata column `col` is one of `values` (e.g. the neutral expression)."""
    joined = cfd_labels(cfd, meta_path, meta_key, ofiq_key, col)
    neutral = joined.filter(pl.col("_expr").is_in([str(v) for v in values])).drop("_expr")
    print(f"cfd neutral subset: {neutral.height} of {cfd.height} rows ({joined['_expr'].drop_nulls().len()} matched in metadata)")
    return neutral


def find_scalar_column(df, component):
    """Exact '<component>.scalar' first, then the only '.scalar' column starting with the component name."""
    exact = f"{component}.scalar"
    if exact in df.columns:
        return exact
    hits = [c for c in df.columns if c.endswith(".scalar") and c.startswith(component)]
    return hits[0] if len(hits) == 1 else None


def scan_threshold(pos, neg_tono, neg_clean, grid=TONO_GRID):
    """Sweep the rule 'scalar < t'. One dict per t: tpr, fpr (all negatives), fpr_tono, fpr_clean, j."""
    neg_all = np.concatenate([neg_tono, neg_clean])
    rows = []
    for t in grid:
        tpr = float((pos < t).mean())
        fpr = float((neg_all < t).mean())
        rows.append({
            "threshold": t, "tpr": tpr, "fpr": fpr,
            "fpr_tono": float((neg_tono < t).mean()) if len(neg_tono) else None,
            "fpr_clean": float((neg_clean < t).mean()) if len(neg_clean) else None,
            "j": tpr - fpr,
        })
    return rows


def pick_threshold(scan, min_tpr, max_fpr, max_fpr_clean):
    """Choose t. validated = TPR, FPR and FPR-on-clean limits all met; else weak (best J >= 0.3) / no_signal.
    Thresholds whose J is within TONO_TIE_TOL of the best are tied: the MIDDLE one is taken (not the edge).
    Returns (status, chosen row, (lowest tied t, highest tied t))."""
    ok = [r for r in scan if r["tpr"] >= min_tpr and r["fpr"] <= max_fpr
          and (r["fpr_clean"] is None or r["fpr_clean"] <= max_fpr_clean)]
    pool = ok if ok else scan
    best_j = max(r["j"] for r in pool)
    tied = sorted((r for r in pool if r["j"] >= best_j - TONO_TIE_TOL), key=lambda r: r["threshold"])
    chosen = tied[len(tied) // 2]
    status = "validated" if ok else ("weak" if best_j >= TONO_WEAK_J else "no_signal")
    return status, chosen, (tied[0]["threshold"], tied[-1]["threshold"])


def _rounded(row):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def tono_thresholds(tono, clean, clean_neutral, min_tpr, max_fpr, max_fpr_clean):
    """One entry per rule of TONO_RULES. Key = '<folder>+<folder>/<component>'."""
    out = {}
    for folders, comp in TONO_RULES:
        key = f"{'+'.join(folders)}/{comp}"
        entry = {"folders": folders, "component": comp}
        col = find_scalar_column(tono, comp)
        if col is None:
            out[key] = {**entry, "status": "missing_column"}
            continue
        in_pos = pl.col("folder").is_in(folders)
        pos = tono.filter(in_pos)[col].drop_nulls().to_numpy()
        neg_tono = tono.filter(~in_pos)[col].drop_nulls().to_numpy()
        use_neutral = comp in EXPRESSION_COMPONENTS and clean_neutral is not None
        ref = clean_neutral if use_neutral else clean
        neg_clean = ref[col].drop_nulls().to_numpy() if ref is not None and col in ref.columns else np.array([])
        entry.update(column=col, clean_negatives="neutral_only" if use_neutral else "all",
                     n_pos=int(len(pos)), n_neg_tono=int(len(neg_tono)), n_neg_clean=int(len(neg_clean)))
        if len(pos) < TONO_MIN_POS or len(neg_tono) + len(neg_clean) < TONO_MIN_POS:
            out[key] = {**entry, "status": "no_data"}
            continue
        scan = scan_threshold(pos, neg_tono, neg_clean)
        status, best, (t_lo, t_hi) = pick_threshold(scan, min_tpr, max_fpr, max_fpr_clean)
        entry["status"] = status
        entry.update(_rounded(best))
        entry["tied_range"] = [t_lo, t_hi]
        if len(folders) > 1:     # TPR of the shared threshold inside each folder
            entry["tpr_per_folder"] = {
                f: round(float((tono.filter(pl.col("folder") == f)[col].drop_nulls().to_numpy() < best["threshold"]).mean()), 4)
                for f in folders}
        entry["reference"] = {str(r["threshold"]): {"tpr": round(r["tpr"], 4), "fpr": round(r["fpr"], 4)}
                              for r in scan if r["threshold"] in REFERENCE_T}
        out[key] = entry
    return out


def tono_scan(tono, clean, top=3):
    """Discovery: for every TONO folder, which components separate it best from the others (best J, no limits)?
    Useful for folders without a rule (la_1, la_2, mkup, pixel, poster, tq ...)."""
    cols = [c for c in tono.columns if c.endswith(".scalar") and c != UQS_COL]
    out = {}
    for folder in sorted(tono["folder"].unique().to_list()):
        rows = []
        for col in cols:
            pos = tono.filter(pl.col("folder") == folder)[col].drop_nulls().to_numpy()
            neg_tono = tono.filter(pl.col("folder") != folder)[col].drop_nulls().to_numpy()
            neg_clean = clean[col].drop_nulls().to_numpy() if clean is not None and col in clean.columns else np.array([])
            if len(pos) < TONO_MIN_POS or len(neg_tono) + len(neg_clean) < TONO_MIN_POS:
                continue
            _, best, _ = pick_threshold(scan_threshold(pos, neg_tono, neg_clean), 0.0, 1.0, 1.0)
            rows.append({"component": col.removesuffix(".scalar"), **_rounded(best)})
        out[folder] = sorted(rows, key=lambda r: -r["j"])[:top]
    return out


# --------------------------------------------------------------------------------------------
# Pose reliability (FERET pose codes) and CFD expression labels
# --------------------------------------------------------------------------------------------
def pose_reliability(feret, filename_col="Filename"):
    """Does a component still work when the head is turned? FERET file names give the pose, the images are
    otherwise comparable, so a shift of the median (frontal -> quarter / half / profile) or a rise of the failure
    rate (null = OFIQ error) is caused by the pose. Verdict: robust / pose_sensitive."""
    if filename_col not in feret.columns:
        return {"status": "missing_column", "column": filename_col}
    code = pl.col(filename_col).cast(pl.Utf8).str.extract(r"_(fa|fb|ra|rb|rc|pl|pr|hl|hr|ql|qr)(?:_|\.)", 1)
    df = feret.with_columns(code.replace(FERET_POSE_GROUP).fill_null("unknown").alias("_pose"))
    sizes = {g: int(n) for g, n in df.group_by("_pose").len().iter_rows()}
    if sizes.get("frontal", 0) < 20:
        return {"status": "no_frontal_images", "group_sizes": sizes}
    comps = [c for c in df.columns if c.endswith(".scalar") and not c.startswith("HeadPose")]
    med = df.group_by("_pose").agg([pl.col(c).median() for c in comps])
    nul = df.group_by("_pose").agg([pl.col(c).is_null().mean() for c in comps])
    med_d = {r["_pose"]: r for r in med.iter_rows(named=True)}
    nul_d = {r["_pose"]: r for r in nul.iter_rows(named=True)}
    out = {}
    for c in comps:
        m = {g: (None if med_d.get(g, {}).get(c) is None else round(med_d[g][c], 1)) for g in POSE_GROUPS}
        n = {g: (None if g not in nul_d else round(nul_d[g][c], 3)) for g in POSE_GROUPS}
        reasons = []
        for g in POSE_GROUPS[1:]:
            if m["frontal"] is not None and m[g] is not None and abs(m[g] - m["frontal"]) > POSE_SHIFT_MAX:
                reasons.append(f"shift@{g}={m[g] - m['frontal']:+.0f}")
        if n["profile"] is not None and n["profile"] > POSE_NULL_MAX:
            reasons.append(f"null@profile={n['profile'] * 100:.0f}%")
        out[c.removesuffix(".scalar")] = {"median": m, "null_rate": n,
                                          "verdict": "robust" if not reasons else "pose_sensitive", "reasons": reasons}
    return {"status": "ok", "group_sizes": sizes, "rules": f"robust if |median shift| <= {POSE_SHIFT_MAX} and "
            f"profile null rate <= {POSE_NULL_MAX}", "components": out}


def print_pose_reliability(res):
    if res.get("status") != "ok":
        print(f"\nPOSE RELIABILITY: {res.get('status')} {res.get('group_sizes', '')}")
        return
    print(f"\nPOSE RELIABILITY on FERET (median scalar by pose group; group sizes {res['group_sizes']})")
    print(f"{'component':<26}{'frontal':>8}{'quarter':>8}{'half':>7}{'profile':>8}{'null@prof':>10}  verdict")
    fmt = lambda v: f"{'n/a':>8}" if v is None else f"{v:>8.1f}"
    for comp, d in res["components"].items():
        m, n = d["median"], d["null_rate"]
        nl = "n/a" if n["profile"] is None else f"{n['profile'] * 100:.0f}%"
        print(f"{comp:<26}{fmt(m['frontal'])}{fmt(m['quarter'])[1:]:>8}{fmt(m['half'])[1:]:>7}{fmt(m['profile'])}{nl:>10}  "
              f"{d['verdict']} {' '.join(d['reasons'])}")


def label_check(df, col, pos_labels, neg_labels, thresholds):
    """Ground-truth check with CFD expression labels. For each t (rule: scalar < t): TPR per positive label and in
    total, FPR on the negative labels."""
    vals = lambda labs: df.filter(pl.col("_expr").is_in(labs))[col].drop_nulls().to_numpy()
    neg, pos = vals(neg_labels), vals(pos_labels)
    rows = []
    for t in thresholds:
        rows.append({"threshold": t,
                     "tpr": round(float((pos < t).mean()), 4), "fpr": round(float((neg < t).mean()), 4),
                     "tpr_by_label": {lab: round(float((vals([lab]) < t).mean()), 4) for lab in pos_labels}})
    return {"column": col, "positives": pos_labels, "negatives": neg_labels,
            "n_pos": int(len(pos)), "n_neg": int(len(neg)), "rows": rows}


def print_label_check(comp, res):
    labs = res["positives"]
    print(f"\nCFD LABELS {comp}: positives {labs} (n={res['n_pos']}) vs negatives {res['negatives']} (n={res['n_neg']})")
    print(f"{'t<':<5}{'TPR':>7}{'FPR':>7}" + "".join(f"{'TPR_' + l:>9}" for l in labs))
    for r in res["rows"]:
        print(f"{r['threshold']:<5}{r['tpr']:>7.2f}{r['fpr']:>7.3f}" + "".join(f"{r['tpr_by_label'][l]:>9.2f}" for l in labs))


# --------------------------------------------------------------------------------------------
# Coverage: how often does each calibrated rule fire in each dataset?
# --------------------------------------------------------------------------------------------
def coverage(rules, datasets):
    """For every rule that has a threshold: fraction of images with <column> < threshold, per dataset.
    Null values are ignored (denominator = valid values). A dataset that is None or lacks the column gives None."""
    out = {}
    for key, r in rules.items():
        if "threshold" not in r:
            continue
        col, t = r["column"], r["threshold"]
        row = {}
        for name, df in datasets.items():
            if df is None or col not in df.columns:
                row[name] = None
                continue
            v = df[col].drop_nulls()
            row[name] = round(float((v < t).cast(pl.Float64).mean()), 4) if v.len() else None
        out[key] = {"status": r["status"], "column": col, "threshold": t, "fraction_flagged": row}
    return out


def print_coverage(cov):
    """One line per rule. '*' = above COVERAGE_HIGH (fires too often), '.' = below COVERAGE_LOW (almost never)."""
    names = list(next(iter(cov.values()))["fraction_flagged"]) if cov else []
    print("\nCOVERAGE (fraction of images where the fact fires;  * > 30% too often,  . < 2% almost never)")
    print(f"{'rule':<26}{'status':<11}{'t<':<5}" + "".join(f"{n:>13}" for n in names))
    for key, d in cov.items():
        cells = []
        for n in names:
            f = d["fraction_flagged"][n]
            if f is None:
                cells.append(f"{'n/a':>13}")
            else:
                mark = "*" if f > COVERAGE_HIGH else ("." if f < COVERAGE_LOW else " ")
                cells.append(f"{f * 100:>11.1f}%{mark}")
        print(f"{key:<26}{d['status']:<11}{d['threshold']:<5}" + "".join(cells))


# --------------------------------------------------------------------------------------------
# What-if: TPR/FPR on TONO and coverage on every dataset for thresholds chosen by hand
# --------------------------------------------------------------------------------------------
def what_if(tono, clean, clean_neutral, datasets, key, thresholds):
    """For the rule `key` (e.g. 'sm/MouthClosed') and each candidate threshold t (rule: scalar < t) return:
    TPR on the defect folders, FPR on the other TONO folders and on clean CFD, and the coverage in each dataset."""
    rule = next(((f, c) for f, c in TONO_RULES if f"{'+'.join(f)}/{c}" == key), None)
    if rule is None:
        raise KeyError(f"unknown rule '{key}'. Available: {[f'{chr(43).join(f)}/{c}' for f, c in TONO_RULES]}")
    folders, comp = rule
    col = find_scalar_column(tono, comp)
    in_pos = pl.col("folder").is_in(folders)
    pos = tono.filter(in_pos)[col].drop_nulls().to_numpy()
    neg_tono = tono.filter(~in_pos)[col].drop_nulls().to_numpy()
    ref = clean_neutral if (comp in EXPRESSION_COMPONENTS and clean_neutral is not None) else clean
    neg_clean = ref[col].drop_nulls().to_numpy()
    rows = []
    for t in thresholds:
        row = {"threshold": t, "tpr": round(float((pos < t).mean()), 4),
               "fpr_tono": round(float((neg_tono < t).mean()), 4),
               "fpr_clean": round(float((neg_clean < t).mean()), 4), "coverage": {}}
        for name, df in datasets.items():
            if df is None or col not in df.columns:
                row["coverage"][name] = None
                continue
            v = df[col].drop_nulls()
            row["coverage"][name] = round(float((v < t).cast(pl.Float64).mean()), 4) if v.len() else None
        rows.append(row)
    return {"column": col, "rows": rows}


def print_what_if(key, res, names=("cfd_neutral", "feret", "glint")):
    print(f"\nWHAT-IF {key}  (rule: scalar < t;  coverage * > 30%)")
    print(f"{'t<':<5}{'TPR':>7}{'FPRtono':>9}{'FPRclean':>10}" + "".join(f"{n:>13}" for n in names))
    for r in res["rows"]:
        cells = ""
        for n in names:
            f = r["coverage"].get(n)
            cells += f"{'n/a':>13}" if f is None else f"{f * 100:>11.1f}%{'*' if f > COVERAGE_HIGH else ' '}"
        print(f"{r['threshold']:<5}{r['tpr']:>7.2f}{r['fpr_tono']:>9.3f}{r['fpr_clean']:>10.3f}" + cells)


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfd", required=True, nargs="+", help="one or more OFIQ CSV files")
    ap.add_argument("--glint", required=True, nargs="+")
    ap.add_argument("--feret", required=True, nargs="+")
    ap.add_argument("--tono", default=None, help="optional: folder with ofiq_<defect>.csv files (TONO)")
    ap.add_argument("--min-tpr", type=float, default=0.7, help="TONO: minimum true positive rate")
    ap.add_argument("--max-fpr", type=float, default=0.2, help="TONO: maximum false positive rate (all negatives)")
    ap.add_argument("--max-fpr-clean", type=float, default=None,
                    help="TONO: maximum FPR on the clean (CFD) images only; default = --max-fpr")
    ap.add_argument("--cfd-meta", default=None, help="CFD metadata CSV, to keep only NEUTRAL CFD images as negatives for MouthClosed / ExpressionNeutrality")
    ap.add_argument("--meta-key", default=None, help="metadata column with the image file name")
    ap.add_argument("--ofiq-key", default=None, help="column of the OFIQ csv with the image file name")
    ap.add_argument("--neutral-col", default=None, help="metadata column with the expression")
    ap.add_argument("--neutral-values", nargs="+", default=None, help="values of that column meaning neutral, e.g. N")
    ap.add_argument("--try", dest="try_rules", nargs="*", default=[], metavar="RULE=t1,t2,...",
                    help="what-if table (needs --tono), e.g. sm/MouthClosed=80,90,96 sm/ExpressionNeutrality=40,60,88")
    ap.add_argument("--out", required=True, help="e.g. outputs/thresholds/thresholds_v1.json")
    args = ap.parse_args()

    frames, errors, paths = {}, {}, {}
    for name, files in (("cfd", args.cfd), ("glint", args.glint), ("feret", args.feret)):
        parts = [clean_df(read(f)) for f in files]
        frames[name] = pl.concat([p[0] for p in parts], how="diagonal_relaxed")
        errors[name] = (pl.concat([p[1] for p in parts]).group_by("component").agg(pl.col("n_errors").sum())
                          .sort("component").to_dicts())
        paths[name] = {"files": [str(f) for f in files], "n_rows": frames[name].height}
        print(f"{name}: {frames[name].height} rows, {frames[name].width} columns")

    doc = {
        "meta": {
            "version": Path(args.out).stem,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "percentiles": list(PERCENTILES),
            "datasets": paths,
            "convention": ("All thresholds are RELATIVE (percentiles of a dataset), not ICAO limits. "
                           "Scalar: 0-100, 100 = best, so low percentiles are the candidate 'bad' thresholds. "
                           "Native: see 'direction'. Pose: degrees, use the absolute percentiles."),
        },
        "uqs": uqs_thresholds(frames),
        "feret_native": feret_native_thresholds(frames["feret"]),
        "glint_pose": glint_pose_thresholds(frames["glint"]),
        "feret_rest": feret_rest_thresholds(frames["feret"]),
        "errors_minus1": errors,
        "pose_reliability": pose_reliability(frames["feret"]),
    }
    if args.tono:
        max_fpr_clean = args.max_fpr if args.max_fpr_clean is None else args.max_fpr_clean
        tono = load_tono(args.tono)
        print(f"tono: {tono.height} rows, folders: {sorted(tono['folder'].unique().to_list())}")
        clean_neutral = None
        meta_args = [args.cfd_meta, args.meta_key, args.ofiq_key, args.neutral_col, args.neutral_values]
        if any(m is not None for m in meta_args):
            if any(m is None for m in meta_args):
                ap.error("--cfd-meta needs --meta-key, --ofiq-key, --neutral-col and --neutral-values together")
            clean_neutral = neutral_subset(frames["cfd"], args.cfd_meta, args.meta_key, args.ofiq_key,
                                           args.neutral_col, args.neutral_values)
        else:
            print("WARNING: no CFD metadata given: MouthClosed / ExpressionNeutrality use ALL CFD images as clean negatives")
        doc["tono_calibrated"] = tono_thresholds(tono, frames["cfd"], clean_neutral, args.min_tpr, args.max_fpr, max_fpr_clean)
        doc["tono_scan"] = tono_scan(tono, frames["cfd"])
        datasets = {"cfd": frames["cfd"], "cfd_neutral": clean_neutral, "feret": frames["feret"],
                    "glint": frames["glint"], "tono_all": tono}
        doc["coverage"] = coverage(doc["tono_calibrated"], datasets)
        if args.try_rules:
            doc["what_if"] = {}
            for spec in args.try_rules:
                key, _, ts = spec.partition("=")
                doc["what_if"][key] = what_if(tono, frames["cfd"], clean_neutral, datasets, key,
                                              [int(x) for x in ts.split(",")])
        doc["meta"]["tono"] = {
            "rule": "fact fires when <component>.scalar < threshold",
            "min_tpr": args.min_tpr, "max_fpr": args.max_fpr, "max_fpr_clean": max_fpr_clean,
            "negatives": "other TONO folders + CFD images (neutral CFD only for expression components, if metadata given)",
            "ties": f"thresholds with J within {TONO_TIE_TOL} of the best are tied: the middle one is chosen",
            "caveat": ("threshold chosen and measured on the same data (no subject split); "
                       "TONO negatives are other defect folders, so FPR is pessimistic"),
        }
    if args.cfd_meta and args.meta_key and args.ofiq_key and args.neutral_col:
        labeled = cfd_labels(frames["cfd"], args.cfd_meta, args.meta_key, args.ofiq_key, args.neutral_col)
        doc["cfd_label_checks"] = {}
        for comp, (pos_l, neg_l, ts) in CFD_EXPR_CHECKS.items():
            col = find_scalar_column(labeled, comp)
            if col is not None:
                doc["cfd_label_checks"][comp] = label_check(labeled, col, pos_l, neg_l, ts)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))

    pooled = doc["uqs"]["pooled"]["percentiles"]
    print("\nUQS pooled:", {k: round(v, 1) for k, v in pooled.items() if v is not None})
    for comp, d in doc["feret_native"].items():
        if "percentiles" in d:
            print(f"FERET native {comp} ({d['direction']}): p5={d['percentiles']['p5']}, p50={d['percentiles']['p50']}, p95={d['percentiles']['p95']}")
    for comp, d in doc["glint_pose"].items():
        print(f"Glint pose {comp}: |angle| p50={d['absolute']['percentiles']['p50']:.1f}, p95={d['absolute']['percentiles']['p95']:.1f} deg")
    print(f"FERET other scalars: {len(doc['feret_rest'])} components")
    for key, d in doc.get("tono_calibrated", {}).items():
        if "threshold" in d:
            fc = "n/a" if d["fpr_clean"] is None else f"{d['fpr_clean']:.2f}"
            print(f"TONO {key:<26} {d['status']:<10} t<{d['threshold']:<3} (tied {d['tied_range'][0]}-{d['tied_range'][1]}) "
                  f"TPR={d['tpr']:.2f} FPR={d['fpr']:.2f} FPRclean={fc} J={d['j']:.2f} [{d['clean_negatives']}]")
        else:
            print(f"TONO {key:<26} {d['status']}")
    if "coverage" in doc:
        print_coverage(doc["coverage"])
    print_pose_reliability(doc["pose_reliability"])
    for comp, res in doc.get("cfd_label_checks", {}).items():
        print_label_check(comp, res)
    for key, res in doc.get("what_if", {}).items():
        print_what_if(key, res)
    print()
    for folder, rows in doc.get("tono_scan", {}).items():
        best = ", ".join(f"{r['component']} t<{r['threshold']} J={r['j']:.2f}" for r in rows)
        print(f"SCAN {folder:<7} -> {best}")
    print("written:", out)


if __name__ == "__main__":
    main()