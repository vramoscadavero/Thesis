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
# Subject of an image = first regex group applied to the file name (no folders).
# TONO: S647458820-GF-A61-EAF-T03-S1-LH-C1-I0003-F00.png -> S647458820 (the same base photos appear in many folders)
# CFD : CFD-AF-200-228-N.jpg -> CFD-AF-200 (one person). A file that does not match becomes its own subject.
DEFAULT_TONO_SUBJECT = r"^(S\d+)-"
DEFAULT_CFD_SUBJECT = r"(CFD-[A-Z]{2}-\d+)-"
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


def add_subject(df, regex, filename_col="Filename"):
    """Add '_subject' (first group of `regex` on the file name without folders; unmatched file -> its own name)
    and '_subject_matched' (True when the regex matched)."""
    base = pl.col(filename_col).cast(pl.Utf8).str.replace(r"^.*[\\/]", "")
    sub = base.str.extract(regex, 1)
    return df.with_columns(pl.coalesce([sub, base.str.replace(r"\.[^.]*$", "")]).alias("_subject"),
                           sub.is_not_null().alias("_subject_matched"))


def subject_split(df, frac, seed):
    """Seeded random split of the SUBJECTS of df: returns (set of calibration subjects, info). The same person
    never ends up on both sides, so the validation part is really unseen."""
    subjects = sorted(df["_subject"].unique().to_list())
    order = np.random.default_rng(seed).permutation(len(subjects))
    n_cal = int(round(len(subjects) * frac))
    calib = {subjects[i] for i in order[:n_cal]}
    return calib, {"n_subjects": len(subjects), "n_calibration": n_cal, "n_validation": len(subjects) - n_cal,
                   "matched_regex": round(float(df["_subject_matched"].mean()), 4)}


def part(df, calib, calibration=True):
    """Rows of df whose subject is (calibration=True) / is not (False) in the calibration set. None stays None."""
    if df is None:
        return None
    m = pl.col("_subject").is_in(sorted(calib))
    return df.filter(m if calibration else ~m)


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval of a proportion k/n (honest even with few samples)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0.0, c - h)), 4), round(float(min(1.0, c + h)), 4)]


def _samples(tono, clean, clean_neutral, folders, comp):
    """(column, positives, TONO negatives, clean negatives, used neutral-only CFD?) for one rule, or None."""
    col = find_scalar_column(tono, comp)
    if col is None:
        return None
    in_pos = pl.col("folder").is_in(folders)
    pos = tono.filter(in_pos)[col].drop_nulls().to_numpy()
    neg_tono = tono.filter(~in_pos)[col].drop_nulls().to_numpy()
    use_neutral = comp in EXPRESSION_COMPONENTS and clean_neutral is not None
    ref = clean_neutral if use_neutral else clean
    neg_clean = ref[col].drop_nulls().to_numpy() if ref is not None and col in ref.columns else np.array([])
    return col, pos, neg_tono, neg_clean, use_neutral


def holdout_metrics(pos, neg_tono, neg_clean, t, min_tpr, max_fpr, max_fpr_clean):
    """TPR / FPR of the rule 'scalar < t' on UNSEEN data, with 95% intervals and a verdict:
    confirmed = the same limits used to choose the threshold (min TPR, max FPR, max FPR on clean) hold here too."""
    neg_all = np.concatenate([neg_tono, neg_clean])
    out = {"n_pos": int(len(pos)), "n_neg_tono": int(len(neg_tono)), "n_neg_clean": int(len(neg_clean))}
    if len(pos) < TONO_MIN_POS or len(neg_all) < TONO_MIN_POS:
        return {**out, "verdict": "too_few_samples"}
    k_pos, k_neg = int((pos < t).sum()), int((neg_all < t).sum())
    tpr, fpr = k_pos / len(pos), k_neg / len(neg_all)
    fpr_tono = float((neg_tono < t).mean()) if len(neg_tono) else None
    fpr_clean = float((neg_clean < t).mean()) if len(neg_clean) else None
    ok = tpr >= min_tpr and fpr <= max_fpr and (fpr_clean is None or fpr_clean <= max_fpr_clean)
    return {**out, "tpr": round(tpr, 4), "tpr_ci": wilson(k_pos, len(pos)), "fpr": round(fpr, 4),
            "fpr_ci": wilson(k_neg, len(neg_all)), "fpr_tono": None if fpr_tono is None else round(fpr_tono, 4),
            "fpr_clean": None if fpr_clean is None else round(fpr_clean, 4), "j": round(tpr - fpr, 4),
            "verdict": "confirmed" if ok else "not_confirmed"}


def tono_thresholds(tono, clean, clean_neutral, min_tpr, max_fpr, max_fpr_clean, val=None):
    """One entry per rule of TONO_RULES. Key = '<folder>+<folder>/<component>'.
    The threshold is chosen on (tono, clean, clean_neutral). If val=(tono_val, clean_val, clean_neutral_val) is given,
    TPR/FPR at the chosen threshold are also measured there (entry['validation'])."""
    out = {}
    for folders, comp in TONO_RULES:
        key = f"{'+'.join(folders)}/{comp}"
        entry = {"folders": folders, "component": comp}
        smp = _samples(tono, clean, clean_neutral, folders, comp)
        if smp is None:
            out[key] = {**entry, "status": "missing_column"}
            continue
        col, pos, neg_tono, neg_clean, use_neutral = smp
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
        if val is not None:
            vs = _samples(val[0], val[1], val[2], folders, comp)
            entry["validation"] = ({"verdict": "missing_column"} if vs is None else
                                   holdout_metrics(vs[1], vs[2], vs[3], best["threshold"], min_tpr, max_fpr, max_fpr_clean))
        out[key] = entry
    return out


def summarise_repeats(runs):
    """runs: list of tono_thresholds() outputs (different subject splits). Stability of threshold and hold-out numbers."""
    acc = {}
    for res in runs:
        for key, e in res.items():
            if "threshold" not in e:
                continue
            d = acc.setdefault(key, {"t": [], "tpr": [], "fpr": [], "ok": []})
            d["t"].append(e["threshold"])
            v = e.get("validation", {})
            if "tpr" in v:
                d["tpr"].append(v["tpr"])
                d["fpr"].append(v["fpr"])
                d["ok"].append(v["verdict"] == "confirmed")
    out = {}
    for key, d in acc.items():
        out[key] = {"n_splits": len(d["t"]), "threshold_min": min(d["t"]), "threshold_median": float(np.median(d["t"])),
                    "threshold_max": max(d["t"]),
                    "val_tpr_mean": round(float(np.mean(d["tpr"])), 4) if d["tpr"] else None,
                    "val_tpr_min": round(float(np.min(d["tpr"])), 4) if d["tpr"] else None,
                    "val_fpr_mean": round(float(np.mean(d["fpr"])), 4) if d["fpr"] else None,
                    "val_fpr_max": round(float(np.max(d["fpr"])), 4) if d["fpr"] else None,
                    "confirmed_share": round(float(np.mean(d["ok"])), 4) if d["ok"] else None}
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


def print_holdout(rules, info):
    ci = lambda v: "n/a" if not v else f"[{v[0]:.2f},{v[1]:.2f}]"
    print(f"\nHOLD-OUT VALIDATION (threshold chosen on calibration subjects; measured on UNSEEN subjects; 95% Wilson interval)")
    print(f"subjects  TONO: {info['tono']['n_calibration']} calibration / {info['tono']['n_validation']} validation   "
          f"CFD: {info['cfd']['n_calibration']} / {info['cfd']['n_validation']}")
    print(f"{'rule':<26}{'t<':<5}{'TPR_cal':>8}{'TPR_val':>9} {'95% CI':<12}{'FPR_val':>8}{'FPRclean':>9}{'n_pos':>6}  verdict")
    for key, d in rules.items():
        v = d.get("validation")
        if v is None or "threshold" not in d:
            continue
        if "tpr" not in v:
            print(f"{key:<26}{d['threshold']:<5}{d['tpr']:>8.2f}{'':>9} {'':<12}{'':>8}{'':>9}{v['n_pos']:>6}  {v['verdict']}")
            continue
        fc = "n/a" if v["fpr_clean"] is None else f"{v['fpr_clean']:.3f}"
        print(f"{key:<26}{d['threshold']:<5}{d['tpr']:>8.2f}{v['tpr']:>9.2f} {ci(v['tpr_ci']):<12}{v['fpr']:>8.3f}{fc:>9}{v['n_pos']:>6}  {v['verdict']}")


def print_repeats(rep):
    print("\nSTABILITY over repeated subject splits (threshold chosen each time on the calibration part)")
    print(f"{'rule':<26}{'splits':>7}{'t min':>7}{'t med':>7}{'t max':>7}{'valTPR':>8}{'minTPR':>8}{'valFPR':>8}{'maxFPR':>8}{'confirmed':>11}")
    f = lambda x: "n/a" if x is None else f"{x:.2f}"
    for key, d in rep.items():
        print(f"{key:<26}{d['n_splits']:>7}{d['threshold_min']:>7.0f}{d['threshold_median']:>7.0f}{d['threshold_max']:>7.0f}"
              f"{f(d['val_tpr_mean']):>8}{f(d['val_tpr_min']):>8}{f(d['val_fpr_mean']):>8}{f(d['val_fpr_max']):>8}"
              f"{f(d['confirmed_share']):>11}")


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
    ap.add_argument("--calib-frac", type=float, default=None,
                    help="hold-out: fraction of the SUBJECTS (e.g. 0.7) used to choose each TONO threshold; "
                         "TPR/FPR are measured on the other subjects. Default: no split (old behaviour)")
    ap.add_argument("--seed", type=int, default=42, help="seed of the subject split")
    ap.add_argument("--repeats", type=int, default=1, help="with --calib-frac: repeat with seed, seed+1, ... and report the stability")
    ap.add_argument("--tono-subject-regex", default=DEFAULT_TONO_SUBJECT, help="group 1 = subject, applied to the TONO file name")
    ap.add_argument("--cfd-subject-regex", default=DEFAULT_CFD_SUBJECT, help="group 1 = subject, applied to the CFD file name")
    ap.add_argument("--out", required=True, help="e.g. outputs/thresholds/thresholds_v1.json")
    args = ap.parse_args()
    if args.calib_frac is not None and not (0.0 < args.calib_frac < 1.0):
        ap.error("--calib-frac must be between 0 and 1 (e.g. 0.7)")
    if args.calib_frac is not None and not args.tono:
        ap.error("--calib-frac needs --tono")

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
    split_info = None
    if args.tono:
        max_fpr_clean = args.max_fpr if args.max_fpr_clean is None else args.max_fpr_clean
        tono = load_tono(args.tono)
        print(f"tono: {tono.height} rows, folders: {sorted(tono['folder'].unique().to_list())}")
        if args.calib_frac is not None:
            tono = add_subject(tono, args.tono_subject_regex)
            frames["cfd"] = add_subject(frames["cfd"], args.cfd_subject_regex)
            for nm, d_ in (("tono", tono), ("cfd", frames["cfd"])):
                share = float(d_["_subject_matched"].mean())
                print(f"{nm}: {d_['_subject'].n_unique()} subjects, regex matched {share:.0%} of the file names")
                if share < 0.9:
                    print(f"WARNING: the {nm} subject regex matches few files: most images count as their own subject, "
                          f"so the split is not by person. Check --{nm}-subject-regex")
        clean_neutral = None
        meta_args = [args.cfd_meta, args.meta_key, args.ofiq_key, args.neutral_col, args.neutral_values]
        if any(m is not None for m in meta_args):
            if any(m is None for m in meta_args):
                ap.error("--cfd-meta needs --meta-key, --ofiq-key, --neutral-col and --neutral-values together")
            clean_neutral = neutral_subset(frames["cfd"], args.cfd_meta, args.meta_key, args.ofiq_key,
                                           args.neutral_col, args.neutral_values)
        else:
            print("WARNING: no CFD metadata given: MouthClosed / ExpressionNeutrality use ALL CFD images as clean negatives")
        split_info = None
        if args.calib_frac is None:
            doc["tono_calibrated"] = tono_thresholds(tono, frames["cfd"], clean_neutral, args.min_tpr, args.max_fpr, max_fpr_clean)
        else:
            def run_split(seed):
                c_t, i_t = subject_split(tono, args.calib_frac, seed)
                c_c, i_c = subject_split(frames["cfd"], args.calib_frac, seed)
                cal = (part(tono, c_t), part(frames["cfd"], c_c), part(clean_neutral, c_c))
                val = (part(tono, c_t, False), part(frames["cfd"], c_c, False), part(clean_neutral, c_c, False))
                res = tono_thresholds(*cal, args.min_tpr, args.max_fpr, max_fpr_clean, val=val)
                return res, {"tono": i_t, "cfd": i_c}
            doc["tono_calibrated"], split_info = run_split(args.seed)
            everything = tono_thresholds(tono, frames["cfd"], clean_neutral, args.min_tpr, args.max_fpr, max_fpr_clean)
            for k_, e_ in doc["tono_calibrated"].items():      # for comparison: the threshold chosen on ALL the data
                if "threshold" in e_ and "threshold" in everything.get(k_, {}):
                    e_["threshold_all_data"] = everything[k_]["threshold"]
            if args.repeats > 1:
                runs = [doc["tono_calibrated"]] + [run_split(args.seed + r)[0] for r in range(1, args.repeats)]
                doc["tono_repeats"] = summarise_repeats(runs)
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
                       "TONO negatives are other defect folders, so FPR is pessimistic"
                       if args.calib_frac is None else
                       "threshold chosen on the calibration subjects, TPR/FPR in 'validation' measured on unseen subjects; "
                       "TONO negatives are other defect folders (the same base photos with a different defect), "
                       "so the FPR is pessimistic; coverage and what-if use ALL the images"),
        }
        if split_info is not None:
            doc["meta"]["tono"]["split"] = {"calib_frac": args.calib_frac, "seed": args.seed, "repeats": args.repeats,
                                            "subjects": split_info, "tono_subject_regex": args.tono_subject_regex,
                                            "cfd_subject_regex": args.cfd_subject_regex}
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
    if split_info is not None:
        print_holdout(doc["tono_calibrated"], split_info)
        if "tono_repeats" in doc:
            print_repeats(doc["tono_repeats"])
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