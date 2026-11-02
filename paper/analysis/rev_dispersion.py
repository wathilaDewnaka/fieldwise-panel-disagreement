"""The choice of dispersion measure: every arm's per-field ranking re-scored against
other measures of the panel's disagreement on each field.

The study's per-field target is the standard deviation of the readers' values (the
coefficient of variation for the Chákṣu size fields). This script recomputes the
per-field disagreement of every test item with seven other measures, from the same
readers' values, and re-scores the stored per-item test predictions against each:
no network is retrained or rescored. The per-field Spearman is invariant to any
per-field rescaling, so only each measure's ordering of the items matters.

    python rev_dispersion.py            # both cohorts
    python rev_dispersion.py LIDC       # one cohort
    python rev_dispersion.py LIDC sd,mad   # some measures (each run saves; reruns resume)
    python rev_dispersion.py show       # print the saved results

Measures (v: one field's values from the readers who recorded it; for Chákṣu sizes
v is divided by its mean first, so every measure is scale-free like the CV):
    sd        standard deviation (the study's target)
    mad       mean absolute deviation from the mean
    gmd       Gini's mean difference (mean absolute difference over reader pairs)
    range     max - min
    leik      Leik's ordinal dispersion, on the field's rating levels
    tw        Tastle-Wierman dissention, on the field's rating levels
    entropy   Shannon entropy of the rating levels (ignores their order)
    pairwise  share of reader pairs that give different levels (Fleiss' per-item
              disagreement; ignores the order of the levels)
Rating levels: LIDC-IDRI the ratings 1..5; Chákṣu the ratios' 0.1 grid and the sizes'
cohort deciles of the value relative to the panel mean, as in the per-field histograms.
Items with fewer than two recorded values on a field take the cohort median, as the
study's target does.
"""
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2].as_posix()  # repository root
import sys, os, pickle
from pathlib import Path
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
from backend.config import paths
from backend.domains import report_condition as RC
from backend.domains.field_opinions import K_CHAKSU, K_LIDC
from backend.notebooks.shared import study_results as R

MEASURES = ("sd", "mad", "gmd", "range", "leik", "tw", "entropy", "pairwise")
ARMS = ("A_cls", "B_kl", "C_emd", "D_reg", "R_rr", "U_edl", "P_emd", "H_fld", "H_fldp", "H_disp")
RIV = tuple(a for a in ARMS if a != "H_fld")
SEEDS = (42, 43, 44)
HERE = Path(__file__).parent
P = paths()
RUNS = Path(P.runs)
DIRS = {"LIDC": [RUNS / "lidc_report_weight03"] + [RUNS / f"lidc_report_seed{s}" for s in SEEDS],
        "Chaksu": [RUNS / "chaksu_report_weight03", RUNS / "chaksu_report_seed42",
                   RUNS / "chaksu_report_seeds43_44"]}


def from_values(v: np.ndarray, lev: np.ndarray, k: int) -> dict:
    """Every measure of one field's values `v` and their levels `lev` (0..k-1)."""
    if len(v) < 2:
        return {m: np.nan for m in MEASURES}
    n = len(v)
    cnt = np.bincount(lev, minlength=k)[:k].astype(float)
    p = cnt / n
    F = np.cumsum(p)[:-1]
    mu = (p * np.arange(k)).sum()
    nz = p > 0
    return {
        "sd": float(v.std()),
        "mad": float(np.abs(v - v.mean()).mean()),
        "gmd": float(np.abs(v[:, None] - v[None, :]).sum() / (n * (n - 1))),
        "range": float(v.max() - v.min()),
        "leik": float(2 * np.minimum(F, 1 - F).sum() / (k - 1)),
        "tw": float(-(p[nz] * np.log2(1 - np.abs(np.arange(k)[nz] - mu) / (k - 1))).sum()),
        "entropy": float(-(p[nz] * np.log(p[nz])).sum()),
        "pairwise": float(1 - (cnt * (cnt - 1)).sum() / (n * (n - 1))),
    }


def lidc_table() -> dict:
    """file -> {measure: (7,)}, from each nodule's rating counts (1..5)."""
    out = {}
    for f in sorted(Path(P.lidc_report_processed).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        n = len(z["annotation_ids"])
        cnt = np.rint(z["opinion_fields"] * n).astype(int)
        if not (cnt.sum(1) == n).all():
            raise ValueError(f"{f.name}: histogram is not a count of {n} readers")
        rows = []
        for j in range(cnt.shape[0]):
            lev = np.repeat(np.arange(K_LIDC), cnt[j])
            rows.append(from_values(lev + 1.0, lev, K_LIDC))
        out[f.name] = {m: np.array([r[m] for r in rows]) for m in MEASURES}
        # the study's own target, to check the reconstruction against
        out[f.name]["_target"] = np.asarray(z["d_per_attribute"], float)
    return out


def chaksu_table() -> dict:
    """file -> {measure: (10,)}, from the experts' recorded measurements."""
    table = RC.chaksu_fields(Path(P.chaksu_raw))
    files = sorted(Path(P.chaksu_report_processed).glob("*.npz"))
    vals = {}
    for f in files:
        uid = str(np.load(f, allow_pickle=True)["series_uid"])
        m = np.full((len(table[uid]), len(RC.CHAKSU_ATTRS)), np.nan)
        for r, row in enumerate(table[uid].values()):
            for j, a in enumerate(RC.CHAKSU_ATTRS):
                try:
                    x = float(row.get(a, ""))
                except ValueError:
                    continue
                if np.isfinite(x) and x > 0:
                    m[r, j] = x
        vals[f.name] = (m, RC.chaksu_raw_profile(table[uid]))
    nr = len(RC.CHAKSU_RATIOS)
    rel = np.concatenate([m[:, nr:] / np.nanmean(m[:, nr:], 0) for m, _ in vals.values()])
    cuts = [np.nanquantile(rel[:, j], np.linspace(0.1, 0.9, 9)) for j in range(rel.shape[1])]
    out = {}
    for name, (m, target) in vals.items():
        rows = []
        for j in range(m.shape[1]):
            v = m[np.isfinite(m[:, j]), j]
            if j < nr:
                lev = np.clip(np.round(v * 10).astype(int), 1, 10) - 1
            else:
                v = v / v.mean() if len(v) else v
                lev = np.searchsorted(cuts[j - nr], v)
            rows.append(from_values(v, lev, K_CHAKSU))
        out[name] = {k: np.array([r[k] for r in rows]) for k in MEASURES}
        out[name]["_target"] = target
    return out


def fill(table: dict) -> dict:
    """NaN (fewer than two values) -> the cohort median of that measure and field."""
    for m in MEASURES + ("_target",):
        X = np.stack([t[m] for t in table.values()])
        med = np.nanmedian(X, axis=0)
        for t in table.values():
            t[m] = np.where(np.isnan(t[m]), med, t[m])
    return table


def agreement(table: dict) -> dict:
    """Per field: Spearman of each measure with SD over the cohort, and its share of
    tied item pairs (how finely it separates the items)."""
    out = {}
    for m in MEASURES:
        X = np.stack([t[m] for t in table.values()])
        S = np.stack([t["sd"] for t in table.values()])
        rho = [R.spearman(X[:, j], S[:, j]) for j in range(X.shape[1])]
        ties = []
        for j in range(X.shape[1]):
            _, c = np.unique(X[:, j], return_counts=True)
            ties.append((c * (c - 1)).sum() / (len(X) * (len(X) - 1)))
        out[m] = {"rho_sd": np.array(rho), "ties": np.array(ties)}
    return out


def check_target(table: dict, res_by_seed: dict) -> float:
    """The reconstructed SD must order every test item exactly as the stored target."""
    worst = 1.0
    for res in res_by_seed.values():
        for k in res:
            r = next(iter(res[k].values()))
            D = np.asarray(r["test_d_profile"], float)
            S = np.stack([table[f]["sd"] for f in r["test_files"]])
            worst = min(worst, min(R.spearman(S[:, j], D[:, j]) for j in range(D.shape[1])))
    return worst


def main(cohorts, measures=MEASURES) -> None:
    out_path = HERE / "rev_dispersion.pkl"
    store = pickle.load(open(out_path, "rb")) if out_path.exists() else {}
    orig = R._profile
    for coh in cohorts:
        table = fill(lidc_table() if coh == "LIDC" else chaksu_table())
        res_by_seed = {s: R.load_run([str(d) for d in DIRS[coh]], s) for s in SEEDS}
        store[(coh, "agreement")] = agreement(table)
        store[(coh, "check")] = check_target(table, res_by_seed)
        print(coh, "items", len(table), "| SD reconstruction vs stored target, worst rho:",
              round(store[(coh, "check")], 6), flush=True)
        for meas in measures:
            if (coh, meas) in store:
                continue
            def prof(fold_res, meas=meas):
                r = next(iter(fold_res.values()))
                return np.stack([table[f][meas] for f in r["test_files"]])
            R._profile = prof
            store[(coh, meas)] = {s: R.primary(res_by_seed[s], rivals=RIV)
                                  for s in SEEDS}
            R._profile = orig
            pickle.dump(store, open(out_path, "wb"))
            print("done", coh, meas, flush=True)
    R._profile = orig


def seed_pool(per_seed: dict) -> dict:
    """Field-disp minus each rival over 15 fold-seed units, fold-stratified interval."""
    out = {}
    for r in RIV:
        deltas, boots = [], []
        for s in SEEDS:
            per = per_seed[s]["contrast"].get(r)
            if not per or any(t is None for t in per):
                continue
            deltas += [t["delta"] for t in per]
            boots.append(np.mean([t["boot"] for t in per], axis=0))
        if boots:
            lo, hi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
            out[r] = (float(np.mean(deltas)), float(lo), float(hi),
                      int(sum(d > 0 for d in deltas)), len(deltas))
    return out


def show() -> None:
    store = pickle.load(open(HERE / "rev_dispersion.pkl", "rb"))
    for coh in ("LIDC", "Chaksu"):
        if (coh, "sd") not in store:
            continue
        ag = store[(coh, "agreement")]
        print(f"\n######## {coh}  (SD reconstruction check: worst rho {store[(coh, 'check')]:.6f})")
        print("measure   rho with SD (mean, min over fields)   tied pairs (mean)")
        for m in MEASURES:
            a = ag[m]
            print(f"  {m:9s} {a['rho_sd'].mean():.3f}  {a['rho_sd'].min():.3f}   {a['ties'].mean():.3f}")
        print("per-field rho (mean of 15 units) by measure:")
        print("  " + "measure".ljust(9) + "".join(f"{a:>8s}" for a in ARMS))
        for m in MEASURES:
            if (coh, m) not in store:
                continue
            ps = store[(coh, m)]
            row = [np.nanmean([np.nanmean(ps[s]["rho"][a]) for s in SEEDS]) for a in ARMS]
            print("  " + m.ljust(9) + "".join(f"{v:8.3f}" for v in row))
        print("Field-disp minus rival: delta [95% CI] wins/15")
        for m in MEASURES:
            if (coh, m) not in store:
                continue
            pool = seed_pool(store[(coh, m)])
            print(f"  {m}")
            for r, (d, lo, hi, w, n) in pool.items():
                print(f"     {r:7s} {d:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{n}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["show"]:
        show()
    else:
        main(args[:1] or ("LIDC", "Chaksu"), tuple(args[1].split(",")) if len(args) > 1 else MEASURES)
        show()
