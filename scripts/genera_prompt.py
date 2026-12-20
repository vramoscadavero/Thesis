import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from genera_soglie import read_many

ROOT = Path(__file__).resolve().parents[1]

# fatto -> (frase difetto, frase aspetto positivo)
FACTS = {
    "eyes_closed": ("eyes closed", "eyes open"),
    "face_occluded": ("face partly covered", "face unobstructed"),
    "eyes_covered": ("eyes partly covered", "eyes clearly visible"),
    "head_covering": ("head covering present", "no head covering"),
    "not_neutral": ("non-neutral expression", "neutral expression"),
    "not_neutral_tono": ("non-neutral expression", "neutral expression"),
    "mouth_open": ("mouth open", "mouth closed"),
    "blurry": ("blurry image", "sharp image"),
    "bad_exposure": ("badly exposed image", "well exposed image"),
    "uneven_light": ("uneven lighting on the face", "even lighting on the face"),
    "bad_background": ("non-uniform background", "uniform background"),
    "eyes_covered_sun": ("eyes covered", "eyes clearly visible"),
    "overexposed": ("overexposed face", "face not overexposed"),
    "unnatural_colour": ("unnatural colours", "natural colours"),
    "too_close_top": ("face cropped too tightly", "proper framing"),
    # fatti RELATIVI (percentile 10 di Glint): entrano nel prompt solo come difetti, mai come aspetti positivi
    "Sharpness_low": ("blurry image", "sharp image"),
    "IlluminationUniformity_low": ("uneven lighting on the face", "even lighting on the face"),
    "BackgroundUniformity_low": ("non-uniform background", "uniform background"),
}

# gravita' decrescente: decide quali fatti restano quando sono troppi
PRIORITY = ["eyes_closed", "face_occluded", "eyes_covered", "eyes_covered_sun", "head_covering", "not_neutral",
            "mouth_open", "blurry", "overexposed", "bad_exposure", "unnatural_colour", "too_close_top",
            "uneven_light", "bad_background",
            "Sharpness_low", "IlluminationUniformity_low", "BackgroundUniformity_low"]

# fatti che restano anche con la testa molto girata
ROBUST = {"overexposed", "unnatural_colour", "head_covering", "not_neutral", "not_neutral_tono", "mouth_open", "blurry", "bad_exposure",
          "uneven_light", "bad_background", "Sharpness_low", "IlluminationUniformity_low",
          "BackgroundUniformity_low"}
# Fatti TONO ancora "non confermati" che usi comunque nel prompt: bassa quota di falsi positivi su CFD/FERET (v5).
# PROVVISORIO: guarda ~10 immagini per fatto prima di fidarti; togli un nome da qui per escluderlo.
APPROVED = {"eyes_covered_sun", "overexposed", "blurry"}
# fatti non calibrati su Glint: spenti se un percorso contiene "glint" (si riattivano con --no-auto-skip)
GLINT_SKIP = {"not_neutral", "not_neutral_tono"}
POSE_DEFAULT = {"turned": 98, "strongly_turned": 65}   # usati solo se mancano nel JSON


def load_facts(soglie_path, include_status=("validated",), include_unconfirmed=False):
    meta = json.loads(Path(soglie_path).read_text())
    facts, pose, seen = [], dict(POSE_DEFAULT), set()
    for r in meta["facts"]:
        if r["fact"] in pose and r["status"] == "validated":
            pose[r["fact"]] = r["threshold"]
            continue
        if r["fact"] not in FACTS or r["status"] not in include_status:
            continue
        if r.get("needs_confirmation") and not include_unconfirmed and r["fact"] not in APPROVED:
            continue
        if r.get("testable") is False:                  # troppo pochi campioni sotto soglia per testarlo
            continue
        if r["component"] in seen or r["fact"] not in PRIORITY and r["fact"] != "not_neutral_tono":
            continue                                    # una sola regola per componente (la prima validata)
        seen.add(r["component"])
        facts.append({"fact": r["fact"], "component": r["component"], "threshold": float(r["threshold"])})
    return facts, pose


def pose_level(yaw, pose):
    if yaw is None or yaw != yaw:
        return "unknown"
    if yaw < pose["strongly_turned"]:
        return "strong"
    if yaw < pose["turned"]:
        return "mild"
    return "ok"


def build_facts(row, facts, pose, max_issues, max_good):
    level = pose_level(row.get("HeadPoseYawFrontal.scalar"), pose)
    issues, good = [], []
    if level == "strong":
        issues_txt = ["head strongly turned (not facing the camera)"]
    elif level == "mild":
        issues_txt = ["head slightly turned"]
    else:
        issues_txt = []
    good_txt = ["head facing the camera"] if level == "ok" else []
    cand_i, cand_g = [], []
    for f in facts:
        v = row.get(f"{f['component']}.scalar")
        if v is None or v != v:
            continue
        if level == "strong" and f["fact"] not in ROBUST:
            continue
        if v < f["threshold"]:
            cand_i.append(f["fact"])
        elif not f["fact"].endswith("_low"):             # i fatti relativi non diventano mai "aspetto positivo"
            cand_g.append(f["fact"])
    rank = lambda name: PRIORITY.index(name) if name in PRIORITY else len(PRIORITY)
    cand_i.sort(key=rank)
    cand_g.sort(key=rank)
    n_i = max(0, max_issues - len(issues_txt))
    n_g = max(0, max_good - len(good_txt))
    issues += cand_i[:n_i]
    good += cand_g[:n_g]
    return (issues_txt + [FACTS[x][0] for x in issues], good_txt + [FACTS[x][1] for x in good],
            ([f"pose_{level}"] if issues_txt else []) + issues, (["pose_ok"] if good_txt else []) + good, level)


def build_prompt(issues, good):
    rules = ("Describe a passport-style face photo in at most 2 fluent sentences (max 45 words, not a list of short "
             "fragments), using ONLY the facts below and mentioning every listed issue. Do not mention numbers, and do not infer identity, age, "
             "gender, emotion or any detail that is not listed. Do not add opinions or adjectives (such as calm, "
             "relaxed or composed). Do not name objects (such as glasses, hats or masks) unless they are listed.")
    if not issues:   # la frase "nessun problema" compare solo quando davvero non ci sono difetti
        rules += " No issues were found: say that no problems were detected among the checked aspects."
    return (f"{rules}\n"
            f"Issues: {'; '.join(issues) or 'none'}.\n"
            f"Good aspects: {'; '.join(good) or 'none'}.")


def trova_soglie(soglie_path=None):
    """Se non indicato, prende l'ultimo outputs/soglie/soglie_v*.json (non _compat)."""
    if soglie_path:
        return Path(soglie_path).expanduser()
    cand = sorted(p for p in (ROOT / "outputs" / "soglie").glob("soglie_v*.json") if not p.stem.endswith("_compat"))
    if not cand:
        raise FileNotFoundError("nessun outputs/soglie/soglie_v*.json: lancia prima scripts/genera_soglie.py")
    return cand[-1]


def _split(files, test_size, seed):
    """Etichetta train/test come prima (solo per compatibilita': con soglie fisse non serve addestrare nulla)."""
    import re

    def group(name):
        m = re.match(r"^(S\d+)", name) or re.match(r"^(\d+)_", name)
        return m.group(1) if m else name

    groups = sorted({group(f) for f in files})
    rng = np.random.default_rng(seed)
    test = set(rng.permutation(groups)[: int(round(len(groups) * test_size))])
    return ["test" if group(f) in test else "train" for f in files]


def _build(ofiq_paths, soglie_path, max_issues, max_good, split_fn, include_status, include_unconfirmed, auto_skip=True):
    meta = json.loads(Path(soglie_path).read_text())
    if "facts" not in meta:
        raise ValueError(f"{soglie_path} non e' un file di genera_soglie.py (manca 'facts'): "
                         "serve outputs/soglie/soglie_v*.json, non i vecchi percentiles.json")
    facts, pose = load_facts(soglie_path, include_status, include_unconfirmed)
    if auto_skip and any("glint" in str(p).lower() for p in ofiq_paths):
        tolti = [f["fact"] for f in facts if f["fact"] in GLINT_SKIP]
        facts = [f for f in facts if f["fact"] not in GLINT_SKIP]
        if tolti:
            print(f"dataset Glint: fatti esclusi perche' non calibrati qui: {tolti}")
    df = read_many(ofiq_paths)
    scal = ["Filename"] + [c for c in df.columns if c.endswith(".scalar")]
    rows = []
    for row in df.select(scal).iter_rows(named=True):
        i_txt, g_txt, i_f, g_f, level = build_facts(row, facts, pose, max_issues, max_good)
        rows.append({"path": row["Filename"], "file": Path(row["Filename"]).name,
                     "issues": "; ".join(i_txt) or "none", "good": "; ".join(g_txt) or "none",
                     "issues_list": json.dumps(i_txt), "good_list": json.dumps(g_txt),
                     "issue_facts": json.dumps(i_f), "good_facts": json.dumps(g_f), "pose_level": level,
                     "prompt": build_prompt(i_txt, g_txt)})
    out = pd.DataFrame(rows)
    out.insert(2, "split", split_fn([r["file"] for r in rows]))
    print(f"fatti usati: {[f['fact'] for f in facts]}")
    print(f"soglie posa: {pose}")
    print("livelli di posa:", out["pose_level"].value_counts().to_dict())
    return out


def genera_prompt_soglie(ofiq_paths, soglie_path, out_csv, max_issues=4, max_good=3, split="test",
                         include_status=("validated", "relative"), include_unconfirmed=False, auto_skip=True):
    out = _build(ofiq_paths, soglie_path, max_issues, max_good, lambda files: [split] * len(files),
                 include_status, include_unconfirmed, auto_skip)
    out_csv = Path(out_csv).expanduser()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"prompt scritti: {len(out)} -> {out_csv}")
    return out


# ---- stesse funzioni della vecchia versione, cosi' gli altri script continuano a funzionare ----
def genera_prompt(csv_path, out_dir, soglie_path=None, test_size=0.2, seed=42, max_issues=4, max_good=3,
                  include_unconfirmed=False, include_status=("validated", "relative"), **_ignorati):
    """Come prima: legge il CSV OFIQ, scrive out_dir/prompt_ofiq_soglie.csv e restituisce il DataFrame.
    percentiles / phrases / use_pose della vecchia versione vengono ignorati: ora le soglie vengono dal JSON."""
    paths = [csv_path] if isinstance(csv_path, (str, Path)) else list(csv_path)
    out = _build(paths, trova_soglie(soglie_path), max_issues, max_good,
                 lambda files: _split(files, test_size, seed), tuple(include_status), include_unconfirmed,
                 _ignorati.get("auto_skip", True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "prompt_ofiq_soglie.csv", index=False)
    return out


def genera_prompt_feret(csv_feret, json_soglie_glint=None, out_dir=".", phrases=None, **kw):
    """Compatibile con la firma vecchia. Il secondo argomento ora e' soglie_v*.json di genera_soglie.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [csv_feret] if isinstance(csv_feret, (str, Path)) else list(csv_feret)
    return genera_prompt_soglie(paths, trova_soglie(json_soglie_glint), out_dir / "prompt_feret_soglie.csv", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ofiq", nargs="+", required=True, help="uno o piu' CSV OFIQ")
    ap.add_argument("--soglie", required=True, help="soglie_v*.json di genera_soglie.py (quello completo)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-issues", type=int, default=4)
    ap.add_argument("--max-good", type=int, default=3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--include-status", nargs="*", default=["validated", "relative"], help="es. validated relative weak")
    ap.add_argument("--include-unconfirmed", action="store_true")
    ap.add_argument("--no-auto-skip", action="store_true", help="su Glint non togliere not_neutral")
    a = ap.parse_args()
    genera_prompt_soglie(a.ofiq, a.soglie, a.out, a.max_issues, a.max_good, a.split, tuple(a.include_status),
                         a.include_unconfirmed, not a.no_auto_skip)


if __name__ == "__main__":
    main()