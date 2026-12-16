"""Soglie OFIQ scegliendo, per ogni aspetto, il dataset con la distribuzione migliore.

Idea:
  1. posa  -> in GRADI su .native, soglie ICAO fisse (+-5, +-5, +-8) e livelli lieve/moderata/forte dai terzili della coda;
  2. regole con etichette (CFD, FERET, TONO) -> soglia validata con TPR/FPR su meta' dei soggetti;
  3. tutti gli altri .scalar -> per ogni componente si confrontano i dataset del --pool, si sceglie quello che copre
     meglio la scala 0-100 (non saturo, non compresso) e le soglie sono percentili di quel dataset;
  4. mappature native->scalar del report OFIQ (Public Report V1.2): servono a controllare che le colonne siano coerenti.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import polars as pl

GRID = np.arange(1, 101)
SAT_FRAC = 0.9                    # quota di campioni sullo stesso valore oltre la quale la colonna e' satura
BINS = np.linspace(0, 100, 21)    # 20 fasce da 5 punti sulla scala OFIQ
MIN_BINS = 4                      # sotto questo numero di fasce occupate la scala e' "compressa"

# Posa in GRADI su .native: (componente, tolleranza, nome corto). Tolleranze ICAO da verificare sullo standard che citi.
POSE_AXES = [("HeadPoseYawFrontal", 5.0, "yaw"),
             ("HeadPosePitchFrontal", 5.0, "pitch"),
             ("HeadPoseRollFrontal", 8.0, "roll")]
PER_SIGN = {"pitch"}              # bordi per segno (il pitch ha il picco a ~+5 gradi)
LEVELS = ("lieve", "moderata", "forte")

# Forza il dataset di riferimento per un componente (altrimenti lo sceglie il punteggio). Es. {"ExpressionNeutrality": "cfd"}
REF_BY_COMP = {}

PHRASES = {
    "eyes_covered": "eyes partly covered",
    "face_occluded": "face partly occluded",
    "turned": "head turned",
    "strongly_turned": "head strongly turned",
    "not_neutral": "non-neutral expression",
    "not_neutral_tono": "non-neutral expression",
    "mouth_open": "mouth open",
    "eyes_closed": "eyes closed",
    "head_covering": "head covering",
    "blurry": "blurry image",
    "uneven_light": "uneven lighting",
    "bad_exposure": "badly exposed image",
    "bad_background": "non-uniform background",
    "eyes_covered_sun": "eyes covered",
    "overexposed": "overexposed face",
    "unnatural_colour": "unnatural colours",
    "too_close_top": "face cropped too tightly",
}
# Frasi per i componenti senza etichette (proposte mie: da rivedere)
PHRASES.update({
    "UnifiedQualityScore_low": "low overall image quality",
    "BackgroundUniformity_low": "non-uniform background",
    "IlluminationUniformity_low": "uneven lighting on the face",
    "LuminanceMean_low": "image too dark or too bright",
    "LuminanceVariance_low": "poorly balanced contrast",
    "UnderExposurePrevention_low": "underexposed face",
    "OverExposurePrevention_low": "overexposed face",
    "DynamicRange_low": "low dynamic range",
    "Sharpness_low": "blurry image",
    "NoCompressionArtifacts_low": "visible compression artifacts",
    "NaturalColour_low": "unnatural colours",
    "SingleFacePresent_low": "more than one face in the image",
    "EyesOpen_low": "eyes closed",
    "MouthClosed_low": "mouth open",
    "EyesVisible_low": "eyes covered",
    "MouthOcclusionPrevention_low": "mouth covered",
    "FaceOcclusionPrevention_low": "face partly occluded",
    "InterEyeDistance_low": "face too small in the image",
    "HeadSize_low": "head size not appropriate",
    "LeftwardCropOfFace_low": "face too close to the left edge",
    "RightwardCropOfFace_low": "face too close to the right edge",
    "MarginAboveTheFace_low": "too little space above the head",
    "MarginBelowTheFace_low": "too little space below the chin",
    "ExpressionNeutrality_low": "non-neutral expression",
    "NoHeadCoverings_low": "head covering",
})


# ---------------------------------------------------------------------------------------------
# Mappature native -> scalar dal Public Report OFIQ V1.2 (sezioni 5.4, 6.x.4, 7.x.4)
# ---------------------------------------------------------------------------------------------
def _sig(x, x0, w):
    """SIGMOID(x, x0, w) = 1 / (1 + exp((x0 - x) / w))"""
    return 1.0 / (1.0 + np.exp(np.clip((x0 - np.asarray(x, float)) / w, -700, 700)))


def _q(v):
    """ROUND del report (mezzo verso l'alto) e taglio su [0, 100]."""
    return np.clip(np.floor(np.asarray(v, float) + 0.5), 0, 100)


def _no_head_covering(q):
    t0, t1 = 0.0, 0.95
    h = lambda x: _sig(t1, 0.02, 0.1) - _sig(x, 0.02, 0.1)
    q = np.asarray(q, float)
    return np.where(q <= t0, 100.0, np.where(q >= t1, 0.0, 100 * h(q) / h(t0)))


def _pose(a):
    return 100 * np.maximum(0, np.cos(np.radians(np.asarray(a, float)))) ** 2


MAPS = {
    "UnifiedQualityScore": lambda q: 100 * _sig(q, 23, 2.6),
    "BackgroundUniformity": lambda q: 190 * (1 - _sig(q, 10, 100)),
    "IlluminationUniformity": lambda q: 100 * np.power(np.clip(q, 0, None), 0.3),
    "LuminanceMean": lambda h: np.ceil(100 * _sig(h, 0.2, 0.05) * (1 - _sig(h, 0.8, 0.05))),
    "LuminanceVariance": lambda v: np.ceil(100 * np.sin(np.pi * 60 * np.asarray(v, float) / (60 * np.asarray(v, float) + 1)) + 0.5),
    "OverExposurePrevention": lambda q: 1 / (np.asarray(q, float) + 0.01),
    "UnderExposurePrevention": lambda q: 120 * (0.832 - _sig(q, 0.92, 0.05)),   # nel report la formula e' scritta con q_o (refuso)
    "DynamicRange": lambda q: 12.5 * np.asarray(q, float),
    "Sharpness": lambda q: 115 * _sig(q, -20, 15) - 14,
    "NoCompressionArtifacts": lambda q: 103 * _sig(q, 0.3308, 0.092) - 0.0278,
    "NaturalColour": lambda q: 200 * (1 - _sig(q, 0, 10)),
    "SingleFacePresent": lambda q: 100 * (1 - np.asarray(q, float)),
    "EyesOpen": lambda q: 100 * _sig(q, 0.02, 0.01),
    "MouthClosed": lambda q: 100 * (1 - _sig(q, 0.2, 0.06)),
    "EyesVisible": lambda q: 100 * (1 - np.asarray(q, float)),
    "MouthOcclusionPrevention": lambda q: 100 * (1 - np.asarray(q, float)),
    "FaceOcclusionPrevention": lambda q: 100 * (1 - np.asarray(q, float)),
    "InterEyeDistance": lambda q: 100 * _sig(q, 70, 20),
    "HeadSize": lambda q: 200 * (1 - _sig(np.abs(np.asarray(q, float) - 0.45), 0, 0.05)),
    "LeftwardCropOfFace": lambda q: 100 * _sig(q, 0.9, 0.1),
    "RightwardCropOfFace": lambda q: 100 * _sig(q, 0.9, 0.1),
    "MarginAboveTheFace": lambda q: 100 * _sig(q, 1.4, 0.1),
    "MarginBelowTheFace": lambda q: 100 * _sig(q, 1.8, 0.1),
    "HeadPoseYawFrontal": _pose,
    "HeadPosePitchFrontal": _pose,
    "HeadPoseRollFrontal": _pose,
    "ExpressionNeutrality": lambda q: 100 * _sig(q, -5000, 5000),
    "NoHeadCoverings": _no_head_covering,
}


def native_to_scalar(comp, q):
    """Scalar OFIQ (intero 0-100) a partire dal valore nativo."""
    with np.errstate(all="ignore"):
        return _q(MAPS[comp](q))


def pose_scalar_equiv(tol):
    """Cosa diventa la tolleranza in gradi sullo scalar, e quanti gradi copre la fascia di quel valore."""
    exact = float(100 * np.cos(np.radians(tol)) ** 2)
    s = float(_q(exact))
    lo = float(np.degrees(np.arccos(np.sqrt(min(1.0, (s + 0.5) / 100)))))
    hi = float(np.degrees(np.arccos(np.sqrt(max(0.0, (s - 0.5) / 100)))))
    return dict(scalar_at_tolerance=int(s), scalar_exact=round(exact, 2), scalar_bin_deg=[round(lo, 2), round(hi, 2)])


def mapping_check(data):
    """Confronta lo scalar nel CSV con quello ricostruito dal nativo con le formule del report."""
    rows = []
    for comp in MAPS:
        nat, sca = f"{comp}.native", f"{comp}.scalar"
        if nat not in data.columns or sca not in data.columns:
            continue
        for ds in sorted(data["dataset"].unique().to_list()):
            d = data.filter(pl.col("dataset") == ds).select(nat, sca).drop_nulls()
            if d.height == 0:
                continue
            diff = np.abs(native_to_scalar(comp, d[nat].to_numpy().astype(float)) - d[sca].to_numpy().astype(float))
            rows.append(dict(component=comp, dataset=ds, n=d.height, max_abs_diff=float(diff.max()),
                             frac_within_1=round(float((diff <= 1).mean()), 4)))
    return pl.DataFrame(rows) if rows else None


# ---------------------------------------------------------------------------------------------
# Lettura dati (invariata rispetto alla versione precedente)
# ---------------------------------------------------------------------------------------------
def read_ragged(path, sep):
    """Righe con il separatore dentro al Filename: le ultime N-1 colonne sono numeri, il resto e' il Filename."""
    rows = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split(sep)
        n = len(header)
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                rows.append(line.rsplit(sep, n - 1))
    bad = [r for r in rows if len(r) != n]
    if bad:
        raise ValueError(f"{path}: {len(bad)} righe con meno di {n} campi, file da controllare")
    df = pl.DataFrame(rows, schema=header, orient="row")
    num = [c for c in header if c != "Filename"]
    try:
        df = df.with_columns([pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).cast(pl.Float64).alias(c) for c in num])
    except Exception as e:
        raise ValueError(f"{path}: i campi in piu' non stanno nel Filename (valori non numerici): {e}")
    n_comma = df.filter(pl.col("Filename").str.contains(sep, literal=True)).height
    print(f"attenzione: {path}: {n_comma} Filename contengono '{sep}' (letti con il formato 'Filename + numeri')")
    return df


def read_ofiq(path):
    path = Path(path).expanduser()
    with open(path, encoding="utf-8") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    try:
        df = pl.read_csv(path, separator=sep, infer_schema_length=None)
    except pl.exceptions.ComputeError:
        df = read_ragged(path, sep)
    df = df.select([c for c in df.columns if not c.startswith("Unnamed")])
    scal = [c for c in df.columns if c.endswith(".scalar")]
    stem = pl.col("Filename").str.split("/").list.last().str.replace(r"\.[A-Za-z0-9]+$", "")
    folder = pl.col("Filename").str.split("/").list.get(-2, null_on_oob=True)
    df = df.with_columns(stem.alias("stem"), folder.alias("folder"))
    return df.with_columns([pl.when(pl.col(c) >= 0).then(pl.col(c)).alias(c) for c in scal])  # -1 = errore


def read_many(paths):
    """Uno o piu' CSV OFIQ (uno per blocco) -> un solo DataFrame."""
    return pl.concat([read_ofiq(p) for p in paths], how="diagonal_relaxed")


def prep_glint(df):
    return df.with_columns(pl.lit("glint").alias("dataset"), pl.col("stem").alias("subject"))


def prep_tono(df):
    return df.with_columns(pl.lit("tono").alias("dataset"), pl.col("stem").alias("subject"))


def prep_cfd(df, manifest):
    m = pl.read_csv(Path(manifest).expanduser(), infer_schema_length=None)
    m = m.select(pl.col("file").str.replace(r"\.[A-Za-z0-9]+$", "").alias("stem"),
                 pl.col("model").cast(pl.Utf8).alias("subject"), pl.col("expr").cast(pl.Utf8)).unique("stem")
    return df.join(m, on="stem", how="left").with_columns(pl.lit("cfd").alias("dataset"))


def prep_feret(df, recordings):
    rec = pl.concat([pl.read_csv(Path(p).expanduser(), infer_schema_length=None) for p in recordings],
                    how="diagonal_relaxed")
    rec = rec.select(
        pl.col("URL_relative").str.split("/").list.last().str.replace(r"\.ppm(\.bz2)?$", "").alias("stem"),
        pl.col("Subject_id").cast(pl.Utf8).alias("subject"),
        pl.col("Subject_Application_Face_Pose_name").alias("pose_gt"),
        pl.col("Subject_Application_Face_Pose_yaw").cast(pl.Float64).alias("yaw_nom"),
        pl.col("Subject_Application_Face_Wearing_glasses").alias("glasses")).unique("stem")
    return df.join(rec, on="stem", how="left").with_columns(pl.lit("feret").alias("dataset"))


def feret():
    return pl.col("dataset") == "feret"


def frontal():
    return feret() & pl.col("pose_gt").is_in(["fa", "fb"])


def cfd():
    return pl.col("dataset") == "cfd"


def tono(*folders):
    return (pl.col("dataset") == "tono") & pl.col("folder").is_in(list(folders))


def tono_other(*folders):
    return (pl.col("dataset") == "tono") & ~pl.col("folder").is_in(list(folders))


GLASSES = dict(pos=lambda: frontal() & (pl.col("glasses") == "Yes"),
               neg=lambda: frontal() & (pl.col("glasses") == "No"))

RULES = [
    dict(comp="EyesVisible", fact="eyes_covered", **GLASSES),
    dict(comp="FaceOcclusionPrevention", fact="face_occluded", **GLASSES),
    dict(comp="HeadPoseYawFrontal", fact="turned",
         pos=lambda: feret() & ~pl.col("pose_gt").is_in(["fa", "fb"]), neg=lambda: frontal()),
    dict(comp="HeadPoseYawFrontal", fact="strongly_turned",
         pos=lambda: feret() & (pl.col("yaw_nom").abs() >= 60), neg=lambda: feret() & (pl.col("yaw_nom").abs() < 60)),
    dict(comp="ExpressionNeutrality", fact="not_neutral",
         pos=lambda: cfd() & pl.col("expr").is_in(["HO", "HC", "A", "F"]), neg=lambda: cfd() & (pl.col("expr") == "N")),
    dict(comp="MouthClosed", fact="mouth_open",
         pos=lambda: cfd() & (pl.col("expr") == "HO"), neg=lambda: cfd() & pl.col("expr").is_in(["N", "HC"])),
    dict(comp="ExpressionNeutrality", fact="not_neutral_tono", confirmed=False,
         pos=lambda: tono("sm"), neg=lambda: tono_other("sm")),
    dict(comp="EyesOpen", fact="eyes_closed", confirmed=False,
         pos=lambda: tono("ce", "ceg"), neg=lambda: tono_other("ce", "ceg")),
    dict(comp="NoHeadCoverings", fact="head_covering", confirmed=False,
         pos=lambda: tono("cap"), neg=lambda: tono_other("cap")),
    dict(comp="Sharpness", fact="blurry", confirmed=False,
         pos=lambda: tono("oof"), neg=lambda: tono_other("oof")),
    # --- scelte dalla scansione TONO (soglie_v4_tono_scan.csv): per ogni cartella il componente con J piu' alto ---
    dict(comp="EyesVisible", fact="eyes_covered_sun", confirmed=False,            # sun: J 1.00, TPR 1.00, FPR 0.00
         pos=lambda: tono("sun"), neg=lambda: tono_other("sun")),
    dict(comp="OverExposurePrevention", fact="overexposed", confirmed=False,      # light: J 0.84 (IlluminationUniformity non la vede)
         pos=lambda: tono("light"), neg=lambda: tono_other("light")),
    dict(comp="LuminanceMean", fact="bad_exposure", confirmed=False, min_tpr=0.5,  # expos: precisa (FPR 0.003) ma TPR ~0.5
         pos=lambda: tono("expos"), neg=lambda: tono_other("expos")),
    dict(comp="NaturalColour", fact="unnatural_colour", confirmed=False,          # sat: J 0.78 con soglia 100 (controlla la copertura)
         pos=lambda: tono("sat"), neg=lambda: tono_other("sat")),
    dict(comp="MarginAboveTheFace", fact="too_close_top", confirmed=False,        # zoom: J 0.95 con soglia 2 (controlla la copertura)
         pos=lambda: tono("zoom"), neg=lambda: tono_other("zoom")),
]


# ---------------------------------------------------------------------------------------------
# Regole con etichette (TPR/FPR su meta' dei soggetti)
# ---------------------------------------------------------------------------------------------
def rates(pos, neg, grid=GRID):
    tpr = (pos[:, None] < grid[None, :]).mean(axis=0)
    fpr = (neg[:, None] < grid[None, :]).mean(axis=0)
    return tpr, fpr


def choose(pos, neg, min_tpr, max_fpr):
    tpr, fpr = rates(pos, neg)
    j = tpr - fpr
    ok = (tpr >= min_tpr) & (fpr <= max_fpr)
    score = np.where(ok, j, -np.inf) if ok.any() else j
    best = np.flatnonzero(score >= score.max() - 1e-9)
    return int(GRID[best[len(best) // 2]])


def evaluate(x, y, subj, min_tpr, max_fpr, k, min_n, seed):
    rng = np.random.default_rng(seed)
    subjects = np.unique(subj)
    ts, tprs, fprs = [], [], []
    for _ in range(k):
        half = rng.permutation(subjects)[: len(subjects) // 2]
        a = np.isin(subj, half)
        xa, ya, xb, yb = x[a], y[a], x[~a], y[~a]
        if min((ya == 1).sum(), (ya == 0).sum(), (yb == 1).sum(), (yb == 0).sum()) < min_n:
            continue
        t = choose(xa[ya == 1], xa[ya == 0], min_tpr, max_fpr)
        tpr, fpr = rates(xb[yb == 1], xb[yb == 0], np.array([t]))
        ts.append(t)
        tprs.append(tpr[0])
        fprs.append(fpr[0])
    if not ts:
        return None
    t_final = int(round(float(np.median(ts))))
    tpr_all, fpr_all = rates(x[y == 1], x[y == 0], np.array([t_final]))
    return dict(threshold=t_final, splits_used=len(ts), threshold_sd=float(np.std(ts)),
                tpr_heldout=float(np.mean(tprs)), tpr_heldout_sd=float(np.std(tprs)),
                fpr_heldout=float(np.mean(fprs)), fpr_heldout_sd=float(np.std(fprs)),
                tpr_all=float(tpr_all[0]), fpr_all=float(fpr_all[0]))


def labelled_rules(data, args):
    rows = []
    for rule in RULES:
        comp, fact = rule["comp"], rule["fact"]
        col = f"{comp}.scalar"
        base = dict(component=comp, fact=fact, method="labels", needs_confirmation=not rule.get("confirmed", True))
        try:
            pos = data.filter(rule["pos"]()).select("subject", col).drop_nulls().with_columns(pl.lit(1).alias("y"))
            neg = data.filter(rule["neg"]()).select("subject", col).drop_nulls().with_columns(pl.lit(0).alias("y"))
        except Exception:
            rows.append({**base, "status": "no_data", "n_pos": 0, "n_neg": 0, "source": "dataset o colonna mancante"})
            continue
        base.update(n_pos=pos.height, n_neg=neg.height)
        if pos.height == 0 or neg.height == 0:
            rows.append({**base, "status": "no_data", "source": "nessun esempio"})
            continue
        sub = pl.concat([pos, neg])
        res = evaluate(sub[col].to_numpy().astype(float), sub["y"].to_numpy(), sub["subject"].to_numpy(),
                       rule.get("min_tpr", args.min_tpr), args.max_fpr, args.k, args.min_n, args.seed)
        if res is None:
            rows.append({**base, "status": "insufficient_data", "source": f"meno di {args.min_n} esempi per classe/meta'"})
            continue
        ok = res["tpr_heldout"] >= rule.get("min_tpr", args.min_tpr) and res["fpr_heldout"] <= args.max_fpr
        dsets = "+".join(data.filter(rule["pos"]())["dataset"].unique().to_list())
        rows.append({**base, **res, "dataset_ref": dsets, "status": "validated" if ok else "weak",
                     "source": f"etichette {dsets} ({fact}), scelta su meta' dei soggetti, misura sull'altra (x{res['splits_used']})"})
    return rows


def tono_scan(data, args):
    """Per ogni cartella TONO prova TUTTI i componenti .scalar (cartella contro le altre) e misura TPR/FPR sulla meta'
    dei soggetti non usata per scegliere la soglia. Serve a scoprire quale componente vede quale difetto, invece di
    indovinarlo nelle RULES. Attenzione: i negativi sono le altre cartelle, che hanno a loro volta difetti."""
    t = data.filter(pl.col("dataset") == "tono")
    if t.height == 0 or "folder" not in t.columns:
        return None
    cols = [c for c in t.columns if c.endswith(".scalar")]
    rows = []
    for fo in sorted(t["folder"].drop_nulls().unique().to_list()):
        for col in cols:
            d = t.select("subject", "folder", col).drop_nulls()
            pos, neg = d.filter(pl.col("folder") == fo), d.filter(pl.col("folder") != fo)
            if min(pos.height, neg.height) < 2 * args.min_n:
                continue
            sub = pl.concat([pos.with_columns(pl.lit(1).alias("y")), neg.with_columns(pl.lit(0).alias("y"))])
            res = evaluate(sub[col].to_numpy().astype(float), sub["y"].to_numpy(), sub["subject"].to_numpy(),
                           args.min_tpr, args.max_fpr, args.k, args.min_n, args.seed)
            if res is None:
                continue
            rows.append(dict(folder=fo, component=col[:-7], n_pos=pos.height, n_neg=neg.height,
                             threshold=res["threshold"], tpr=round(res["tpr_heldout"], 3),
                             fpr=round(res["fpr_heldout"], 3), j=round(res["tpr_heldout"] - res["fpr_heldout"], 3),
                             ok=res["tpr_heldout"] >= args.min_tpr and res["fpr_heldout"] <= args.max_fpr))
    if not rows:
        return None
    return pl.DataFrame(rows).sort(["folder", "j"], descending=[False, True])


# ---------------------------------------------------------------------------------------------
# Split calibrazione / test
# ---------------------------------------------------------------------------------------------
def split_calib(data, frac, seed):
    """Divide per soggetto, dentro ogni dataset: 'calib' stima bordi e scelta del dataset, 'holdout' serve al test.
    Con frac >= 1 non divide (calib = tutto, holdout vuoto)."""
    if frac >= 1.0:
        return data, data.head(0)
    rng = np.random.default_rng(seed)
    parts = []
    for ds in sorted(data["dataset"].unique().to_list()):
        d = data.filter(pl.col("dataset") == ds)
        subs = sorted(d["subject"].drop_nulls().unique().to_list())
        chosen = [subs[i] for i in rng.permutation(len(subs))[: int(len(subs) * frac)]]
        parts.append(d.filter(pl.col("subject").is_in(chosen)))
    calib = pl.concat(parts)
    holdout = data.join(calib.select("dataset", "stem"), on=["dataset", "stem"], how="anti")
    return calib, holdout


# ---------------------------------------------------------------------------------------------
# Posa in gradi (.native): dataset con la coda piu' popolata
# ---------------------------------------------------------------------------------------------
def pose_rows(calib, pool, min_tail):
    present = set(calib["dataset"].unique().to_list())
    avail = [d for d in pool if d in present] or sorted(present)
    rows = []
    for comp, tol, short in POSE_AXES:
        col = f"{comp}.native"
        if col not in calib.columns:
            continue
        cand = {}
        for ds in avail:
            x = calib.filter(pl.col("dataset") == ds)[col].drop_nulls().to_numpy().astype(float)
            if len(x) == 0:
                continue
            pos, neg = x[x > tol], -x[x < -tol]
            if short in PER_SIGN:
                cand[ds] = dict(tails={"pos": pos, "neg": neg}, k=min(len(pos), len(neg)), n=len(x), n_pos=len(pos), n_neg=len(neg))
            else:
                pooled = np.concatenate([pos, neg])
                cand[ds] = dict(tails={"pos": pooled, "neg": pooled}, k=len(pooled), n=len(x), n_pos=len(pos), n_neg=len(neg))
        if not cand:
            continue
        forced = REF_BY_COMP.get(comp)
        best = forced if forced in cand else max(cand, key=lambda d: cand[d]["k"])   # a parita' vince il primo del pool
        c = cand[best]
        edges = {s: ([float(np.percentile(t, 100 / 3)), float(np.percentile(t, 200 / 3))] if len(t) >= min_tail else None)
                 for s, t in c["tails"].items()}
        rows.append(dict(component=comp, fact=f"{short}_graded", method="native_graded", status="pose_native",
                         needs_confirmation=False, tolerance_deg=tol, dataset_ref=best,
                         edges_pos_deg=edges["pos"], edges_neg_deg=edges["neg"],
                         n_tail_pos=c["n_pos"], n_tail_neg=c["n_neg"],
                         candidates={d: int(v["k"]) for d, v in cand.items()},
                         **pose_scalar_equiv(tol),
                         source=(f"soglia fissa +-{tol:g} gradi; dataset con la coda piu' popolata: {best}; bordi = terzili di |angolo| "
                                 f"oltre soglia{' (per segno)' if short in PER_SIGN else ' (|angolo| unito)'}; "
                                 f"None = coda sotto {min_tail} campioni, un solo livello")))
    return rows


def pose_level(x, tol, e_pos, e_neg):
    """Etichetta per ogni angolo: ok, oppure pos/neg + lieve/moderata/forte (o 'oltre' se i bordi mancano)."""
    out = np.full(len(x), "ok", dtype=object)
    a = np.abs(x)
    for sign, e, m in (("pos", e_pos, x > tol), ("neg", e_neg, x < -tol)):
        if not m.any():
            continue
        if e is None:
            out[m] = f"{sign}_oltre"
        else:
            lv = np.where(a[m] <= e[0], LEVELS[0], np.where(a[m] <= e[1], LEVELS[1], LEVELS[2]))
            out[m] = [f"{sign}_{v}" for v in lv]
    return out


# ---------------------------------------------------------------------------------------------
# Scelta del dataset migliore per ogni componente .scalar
# ---------------------------------------------------------------------------------------------
def dist_stats(x):
    """Quanto bene una distribuzione copre la scala OFIQ 0-100: entropia sulle 20 fasce x (1 - quota della moda)."""
    n = len(x)
    counts = np.histogram(x, bins=BINS)[0]
    p = counts[counts > 0] / n
    entropy = max(0.0, float(-(p * np.log(p)).sum() / np.log(len(counts))))
    vals, c = np.unique(np.round(x), return_counts=True)
    mode_share = float(c.max() / n)
    return dict(n=n, mode_value=float(vals[c.argmax()]), mode_share=mode_share, entropy=entropy,
                bins_used=int((counts > 0).sum()), vmin=float(x.min()), vmax=float(x.max()),
                score=entropy * (1 - mode_share))


def rank_all(calib, pool, min_n):
    present = set(calib["dataset"].unique().to_list())
    avail = [d for d in pool if d in present] or sorted(present)
    rows = []
    for col in [c for c in calib.columns if c.endswith(".scalar") and not c.startswith("HeadPose")]:
        comp = col[:-7]
        for ds in avail:
            x = calib.filter(pl.col("dataset") == ds)[col].drop_nulls().to_numpy().astype(float)
            if len(x) == 0:
                continue
            rows.append(dict(component=comp, dataset=ds, eligible=len(x) >= min_n, **dist_stats(x)))
    return rows


def fallback_rows(calib, ranking, covered, pct, pct_strong, min_n, min_below, tie_margin=0.05):
    rows = []
    by_comp = {}
    for r in ranking:
        by_comp.setdefault(r["component"], []).append(r)
    for comp, cands in by_comp.items():
        if comp in covered:
            continue
        elig = [r for r in cands if r["eligible"]]
        forced = REF_BY_COMP.get(comp)
        base = dict(component=comp, fact=f"{comp}_low", needs_confirmation=False, n_pos=None)
        alt = ", ".join(f"{r['dataset']}={r['score']:.2f}" for r in cands)
        if forced and any(r["dataset"] == forced for r in cands):
            best = next(r for r in cands if r["dataset"] == forced)
            why = f"dataset imposto ({forced})"
        elif elig:
            top = max(r["score"] for r in elig)
            near = [r for r in elig if r["score"] >= top - tie_margin]       # differenze piccole = rumore
            best = max(near, key=lambda r: (r["n"], r["score"]))              # a parita' vince il dataset piu' numeroso
            why = f"dataset scelto per punteggio ({alt})" + (f"; pareggio entro {tie_margin:g}, vince il piu' numeroso" if len(near) > 1 else "")
        else:
            rows.append(dict(**base, n_neg=0, method="none", status="insufficient_data", testable=False,
                             source=f"meno di {min_n} valori in tutti i dataset del pool"))
            continue
        ds = best["dataset"]
        x = calib.filter(pl.col("dataset") == ds)[f"{comp}.scalar"].drop_nulls().to_numpy().astype(float)
        base.update(n_neg=len(x), dataset_ref=ds)
        desc = f"{why}; {best['bins_used']}/20 fasce occupate, moda {best['mode_value']:.0f} al {best['mode_share']:.0%}"
        if best["mode_share"] >= 0.999:
            rows.append(dict(**base, method="none", status="degenerate", testable=False,
                             source=f"costante a {best['mode_value']:.0f} in tutti i dataset del pool ({alt}): controlla l'output OFIQ"))
            continue
        if best["mode_share"] >= SAT_FRAC and best["mode_value"] >= 99:
            t, ts, status = 100.0, None, "saturated_binary"
            note = "saturo in alto: scatta con qualsiasi calo"
        elif best["mode_share"] >= SAT_FRAC and best["mode_value"] <= 1:
            rows.append(dict(**base, method="none", status="saturated_low", testable=False,
                             source=f"{desc}: quasi tutto a 0 anche nel dataset migliore, la mappatura OFIQ non discrimina qui"))
            continue
        else:
            t = round(float(np.percentile(x, pct)), 1)
            ts = round(float(np.percentile(x, pct_strong)), 1)
            if ts >= t or ts <= 0 or int((x < ts).sum()) < min_below:     # forte = 0 o con troppi pochi campioni non serve
                ts = None
            status = "compressed" if best["bins_used"] < MIN_BINS else "relative"
            note = (f"scala compressa tra {best['vmin']:.0f} e {best['vmax']:.0f}: soglia poco assoluta"
                    if status == "compressed" else f"percentili {pct:g} e {pct_strong:g} di {ds} (relativi)")
        n_below = int((x < t).sum())
        extra = {"threshold_strong": ts} if ts is not None else {}
        rows.append(dict(**base, method="binary" if status == "saturated_binary" else "percentile", threshold=t, **extra,
                         status=status, n_below_ref=n_below, testable=n_below >= min_below,
                         source=f"{desc}; {note}" + ("" if n_below >= min_below else f"; solo {n_below} campioni sotto soglia")))
    return rows


# ---------------------------------------------------------------------------------------------
# Tabelle di copertura e file compatibile
# ---------------------------------------------------------------------------------------------
def coverage_scalar(data, rows):
    parts = []
    for r in rows:
        t = r.get("threshold")
        col = f"{r['component']}.scalar"
        if t is None or col not in data.columns:
            continue
        g = (data.group_by("dataset")
                 .agg(pl.col(col).drop_nulls().len().alias("n"), (pl.col(col) < t).sum().alias("n_below"))
                 .with_columns(pl.lit(r["component"]).alias("component"), pl.lit(r["fact"]).alias("fact"),
                               pl.lit(float(t)).alias("threshold"))
                 .with_columns((pl.col("n_below") / pl.col("n")).round(3).alias("frac_below")))
        parts.append(g.select("component", "fact", "dataset", "threshold", "n", "n_below", "frac_below"))
    return pl.concat(parts).sort("component", "fact", "dataset") if parts else None


def coverage_pose(data, rows):
    out = []
    for r in rows:
        if r["method"] != "native_graded":
            continue
        col = f"{r['component']}.native"
        for ds in sorted(data["dataset"].unique().to_list()):
            x = data.filter(pl.col("dataset") == ds)[col].drop_nulls().to_numpy().astype(float)
            if len(x) == 0:
                continue
            lv = pose_level(x, r["tolerance_deg"], r["edges_pos_deg"], r["edges_neg_deg"])
            for k, n in zip(*np.unique(lv.astype(str), return_counts=True)):
                out.append(dict(component=r["component"], dataset=ds, level=str(k), n=int(n)))
    return pl.DataFrame(out).sort("component", "dataset", "level") if out else None


def compat_json(rows, include, unconfirmed=False):
    ok = {"validated"} | set(include)
    out = {}
    for r in rows:
        if r["component"].startswith("HeadPose") or r["status"] not in ok or r["component"] in out:
            continue
        if r.get("threshold") is None or r.get("testable") is False:
            continue
        if r.get("needs_confirmation") and not unconfirmed:
            continue
        out[r["component"]] = {"method": "binary", "thresholds": [float(r["threshold"])],
                               "names": ["very_low", "high"], "source": r["source"], "status": r["status"],
                               "dataset": r.get("dataset_ref"), "n": (r.get("n_pos") or 0) + (r.get("n_neg") or 0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glint", nargs="+", help="uno o piu' CSV OFIQ")
    ap.add_argument("--feret", nargs="+", help="uno o piu' CSV OFIQ")
    ap.add_argument("--feret-recordings", nargs="+")
    ap.add_argument("--cfd", nargs="+", help="uno o piu' CSV OFIQ")
    ap.add_argument("--cfd-manifest")
    ap.add_argument("--tono", nargs="+", help="uno o piu' CSV OFIQ")
    ap.add_argument("--out", required=True, help="es. outputs/soglie/soglie_v3.json")
    ap.add_argument("--pool", nargs="+", default=["glint", "feret", "cfd"],
                    help="dataset tra cui scegliere il migliore per ogni aspetto (TONO e' escluso: ha difetti inseriti a mano)")
    ap.add_argument("--min-tpr", type=float, default=0.7)
    ap.add_argument("--max-fpr", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=20, help="divisioni casuali per soggetto")
    ap.add_argument("--min-n", type=int, default=20, help="esempi minimi per classe (regole) o per dataset (scelta)")
    ap.add_argument("--pct", type=float, default=10, help="percentile 'lieve' per i componenti senza etichette")
    ap.add_argument("--pct-strong", type=float, default=3, help="percentile 'forte' per i componenti senza etichette")
    ap.add_argument("--min-tail", type=int, default=60, help="campioni minimi oltre soglia per graduare la posa")
    ap.add_argument("--min-below", type=int, default=30, help="campioni minimi sotto soglia perche' un fatto sia testabile")
    ap.add_argument("--tie-margin", type=float, default=0.05,
                    help="se due dataset differiscono di meno di cosi' nel punteggio, vince quello con piu' campioni")
    ap.add_argument("--calib-frac", type=float, default=1.0,
                    help="frazione di soggetti (per dataset) usata per scelta e bordi; il resto va in *_test_stems.txt")
    ap.add_argument("--include", nargs="*", default=["relative", "saturated_binary"],
                    help="stati extra nel file compatibile (oltre a validated): relative saturated_binary compressed weak")
    ap.add_argument("--include-unconfirmed", action="store_true", help="nel file compatibile includi anche le regole TONO non confermate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frames = []
    if args.glint:
        frames.append(prep_glint(read_many(args.glint)))
    if args.feret:
        frames.append(prep_feret(read_many(args.feret), args.feret_recordings))
    if args.cfd:
        frames.append(prep_cfd(read_many(args.cfd), args.cfd_manifest))
    if args.tono:
        frames.append(prep_tono(read_many(args.tono)))
    data = pl.concat(frames, how="diagonal_relaxed")
    print("immagini per dataset:", dict(data["dataset"].value_counts().iter_rows()))

    chk = mapping_check(data)
    if chk is not None:
        bad = chk.filter(pl.col("frac_within_1") < 0.99)
        print(f"\nCONTROLLO MAPPATURE (formule del report OFIQ): {chk.height - bad.height}/{chk.height} coppie componente-dataset coerenti")
        if bad.height:
            print("da controllare (scalar nel CSV diverso da quello ricostruito):")
            print(bad)

    calib, holdout = split_calib(data, args.calib_frac, args.seed)
    if args.calib_frac < 1.0:
        print("calibrazione:", dict(calib["dataset"].value_counts().iter_rows()),
              "| test:", dict(holdout["dataset"].value_counts().iter_rows()))

    rows = labelled_rules(calib, args)      # solo la meta' di calibrazione: il resto resta pulito per il test
    scan = tono_scan(calib, args)
    # una regola non confermata non copre il componente nel file compatibile: in quel caso serve il ripiego sui percentili
    covered = {r["component"] for r in rows
               if r["status"] == "validated" and (not r["needs_confirmation"] or args.include_unconfirmed)}
    rows += pose_rows(calib, args.pool, args.min_tail)
    ranking = rank_all(calib, args.pool, args.min_n)
    rows += fallback_rows(calib, ranking, covered, args.pct, args.pct_strong, args.min_n, args.min_below, args.tie_margin)
    for r in rows:
        r["issue_phrase"] = PHRASES.get(r["fact"])

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    pose = {r["fact"].split("_")[0]: {k: r[k] for k in ("component", "tolerance_deg", "dataset_ref", "edges_pos_deg", "edges_neg_deg")}
            for r in rows if r["method"] == "native_graded"}
    meta = dict(version=out.stem, created=datetime.datetime.now().isoformat(timespec="seconds"),
                convention=("scalar 0-100, alto = meglio; il fatto scatta se scalar < threshold. "
                            "Posa (method=native_graded): gradi, ok se |angolo| <= tolerance_deg, poi livelli lieve/moderata/forte "
                            "dai bordi edges_pos_deg / edges_neg_deg. Mappature native->scalar: OFIQ Public Report V1.2"),
                params=dict(min_tpr=args.min_tpr, max_fpr=args.max_fpr, k=args.k, min_n=args.min_n, pct=args.pct,
                            pct_strong=args.pct_strong, min_tail=args.min_tail, min_below=args.min_below, tie_margin=args.tie_margin,
                            calib_frac=args.calib_frac, pool=args.pool, ref_by_comp=REF_BY_COMP, seed=args.seed))
    doc = {"meta": meta, "facts": rows, "pose": pose, "ranking": ranking,
           "mapping_check": chk.to_dicts() if chk is not None else []}
    out.write_text(json.dumps(doc, indent=2, default=float))
    compat_path = out.with_name(out.stem + "_compat.json")
    compat_path.write_text(json.dumps(compat_json(rows, args.include, args.include_unconfirmed), indent=2))
    rank_df = pl.DataFrame(ranking, infer_schema_length=None) if ranking else None
    if rank_df is not None:
        rank_df.sort("component", "score", descending=[False, True]).write_csv(out.with_name(out.stem + "_ranking.csv"))
    if args.calib_frac < 1.0:
        stems_path = out.with_name(out.stem + "_test_stems.txt")
        stems_path.write_text("\n".join(sorted(f"{d}/{s}" for d, s in holdout.select("dataset", "stem").iter_rows())))
        print("immagini di test:", stems_path)

    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_fmt_str_lengths(40)
    show = pl.DataFrame(rows, infer_schema_length=None)
    cols = [c for c in ["component", "fact", "dataset_ref", "threshold", "threshold_strong", "status", "testable", "n_below_ref",
                        "tpr_heldout", "fpr_heldout", "needs_confirmation"] if c in show.columns]
    print("\nSOGLIE")
    print(show.select(cols))

    if scan is not None:
        scan.write_csv(out.with_name(out.stem + "_tono_scan.csv"))
        print("\nTONO: i 3 componenti migliori per cartella (J = TPR - FPR sulla meta' non usata; ok = TPR e FPR nei limiti)")
        print(scan.group_by("folder", maintain_order=True).head(3))
        print("tabella completa:", out.with_name(out.stem + "_tono_scan.csv"))

    prow = [r for r in rows if r["method"] == "native_graded"]
    if prow:
        print("\nPOSA: tolleranza in gradi e cosa diventa sullo scalar")
        for r in prow:
            print(f"  {r['component']}: +-{r['tolerance_deg']:g} gradi -> scalar {r['scalar_exact']} (arrotondato {r['scalar_at_tolerance']}), "
                  f"quel valore copre {r['scalar_bin_deg'][0]}-{r['scalar_bin_deg'][1]} gradi: sullo scalar il confine ICAO non si separa; usa .native")
    cp = coverage_pose(data, rows)
    if cp is not None:
        print("\nPOSA: campioni per livello e dataset (bordi congelati)")
        print(cp)
    cs = coverage_scalar(data, rows)
    if cs is not None:
        print("\nSCALAR: campioni sotto soglia per dataset (n_below piccolo = poco da testare)")
        print(cs)
    print("\nscritti:", out, compat_path, out.with_name(out.stem + "_ranking.csv"))


if __name__ == "__main__":
    main()