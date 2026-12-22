"""Reproduce the results of the paper.

Usage (see README.md for the data and embedding files):
  python scripts/reproduce.py main      --data aminer18 --aminer-zip na-data-kdd18.zip --emb emb/
  python scripts/reproduce.py main      --data arnetminer --arnetminer-dir arnetminer_csv/ --emb emb/
  python scripts/reproduce.py main      --data kisti --kisti kisti.parquet --kisti-profile kisti_block_profile.csv --emb emb/ --retune
  python scripts/reproduce.py main      --data lagos --lagos lagos_and_block_trimmed.parquet --emb emb/ --retune
  python scripts/reproduce.py ablation  --aminer-zip ... --arnetminer-dir ... --emb emb/
  python scripts/reproduce.py sensitivity --aminer-zip ... --emb emb/
  python scripts/reproduce.py missing   --aminer-zip ... --emb emb/
  python scripts/reproduce.py runtime   --aminer-zip ... --emb emb/
  python scripts/reproduce.py mhcf      --arnetminer-dir ... --emb emb/
  python scripts/reproduce.py blocks    (all data paths)      -> writes blocks/*.txt
Outputs go to results/ as CSV files.
"""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from tkb_and import data as D
from tkb_and.embeddings import EmbeddingStore
from tkb_and.metrics import aggregate, bootstrap, cv_retune, per_name_f1, pick_theta, score_block
from tkb_and.pipeline import DELTA, OPERATING_POINTS, run_dataset, stage4_labels
from tkb_and.stage5 import COAUTHOR_RULES, attach_block, prepare_blocks, scaled_masses
from tkb_and.stages import simple_coauthor_merge

OUT = Path("results"); OUT.mkdir(exist_ok=True)
GRID = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26] + [round(0.30 + 0.04 * i, 2) for i in range(16)]


def load(args, which):
    if which in ("aminer18_train", "aminer18_test"):
        tr, te, persons = D.load_aminer18(args.aminer_zip)
        return (tr if which == "aminer18_train" else te), persons
    if which == "arnetminer":
        return D.load_arnetminer(args.arnetminer_dir)
    if which == "kisti":
        return D.load_s2and(args.kisti, args.kisti_profile)
    if which == "lagos":
        return D.load_lagos(args.lagos)
    if which == "lagos_sample":
        return D.load_lagos(args.lagos, sample=True)
    raise ValueError(which)


def store_for(args, dfs):
    st = EmbeddingStore()
    if args.emb:
        st.load_dir(args.emb)
    for d in dfs:
        st.embed_missing(d, budget_usd=args.budget)
    return st


def summary(rows):
    df = pd.DataFrame(rows)
    return pd.DataFrame([dict(setting=s, **aggregate(x)) for s, x in df.groupby("setting", sort=False)])


def grid_rows(blocks, inits, rule, mode="NOSPEC", masses=None, grid=GRID):
    from tkb_and.stage5 import MASSES
    per = []
    for th in grid:
        for n, Bk in blocks.items():
            lab = attach_block(Bk, inits[n], th, DELTA, mode, COAUTHOR_RULES[rule] if isinstance(rule, str) else rule, masses or MASSES)
            per.append(score_block(n, Bk.b.label, lab, theta=th))
    return pd.DataFrame(per)


def cmd_main(args):
    names = {"aminer18": "aminer18_test"}.get(args.data, args.data)
    df, persons = load(args, names)
    st = store_for(args, [df])
    t0 = time.time()
    bl, labels, rows = run_dataset(df, persons, st)
    print(f"{args.data}: {df.name.nunique()} blocks, {len(df)} publications ({time.time() - t0:.0f} s)")
    S = summary(rows); S["protocol"] = "transfer"
    out = [S]
    if args.retune:
        if args.data == "lagos":     # theta chosen on the 1,000-block sample only; main result = the other 6,914 blocks
            sm, sp = load(args, "lagos_sample")
            in_sample = set(sm.name.unique())
            sbl = prepare_blocks(sm, sp, stage4_labels(sm, sp, st), st)
            for op, cfg in OPERATING_POINTS.items():
                g = grid_rows(*sbl, cfg["rule"])
                gg = pd.DataFrame([(th, *list(aggregate(x).values())[:3]) for th, x in g.groupby("theta")], columns=["theta", "P", "R", "F1"])
                th = pick_theta(gg, op)
                _, _, r2 = run_dataset(df, persons, st, ops=(op,), thetas={op: th}, blocks=bl)
                r2 = [r for r in r2 if r["setting"] == op]
                for tag, rr in [("blocks not used to choose theta", [r for r in r2 if r["name"] not in in_sample]), ("all blocks", r2)]:
                    s2 = summary(rr); s2["protocol"] = f"re-tuned (theta {th}), {tag}"; out.append(s2)
        else:                        # 5-fold x 20-repeat cross-validation over the names of the dataset
            for op, cfg in OPERATING_POINTS.items():
                cv = cv_retune(grid_rows(*bl, cfg["rule"]), op)
                m = cv.drop(columns=["rep", "fold"]).mean()
                out.append(pd.DataFrame([dict(setting=op, protocol=f"re-tuned (theta mode {cv.theta.mode().iloc[0]})", **m.drop("theta").to_dict())]))
    R = pd.concat(out, ignore_index=True)
    R.to_csv(OUT / f"main_{args.data}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"main_{args.data}_per_block.csv", index=False)
    print(R.round(4).to_string(index=False))


VARIANTS = {  # name: (no-year stages, OP1 rule, OP2 rule, mode)
    "Full method": (False, "TW_HARD+CN", "TW_SOFT+CN", "NOSPEC"),
    "No temporal coauthor weight": (False, "CN_ONLY", "CN_ONLY", "NOSPEC"),
    "No common-name weight": (False, "TW_HARD", "TW_SOFT", "NOSPEC"),
    "No coauthor weights": (False, "NONE", "NONE", "NOSPEC"),
    "No variant layers": (False, "TW_HARD+CN", "TW_SOFT+CN", "NOSPEC+NO_VARIANTS"),
    "No temporal affiliation rule": (False, "TW_HARD+CN", "TW_SOFT+CN", "NOSPEC+NO_TIME"),
    "Plain sum instead of Yager's rule": (False, "TW_HARD+CN", "TW_SOFT+CN", "NOSPEC+SUM"),
    "No year-based stages": (True, "TW_HARD+CN", "TW_SOFT+CN", "NOSPEC"),
    "No year processing": (True, "CN_ONLY", "CN_ONLY", "NOSPEC+NO_TIME"),
}


def cmd_ablation(args):
    data = {k: load(args, k) for k in ["aminer18_train", "aminer18_test", "arnetminer"]}
    st = store_for(args, [d for d, _ in data.values()])
    BL = {(k, ny): prepare_blocks(d, p, stage4_labels(d, p, st, noyear=ny), st) for k, (d, p) in data.items() for ny in (False, True)}
    sel, per, grids = [], [], []
    for v, (ny, r1, r2, mode) in VARIANTS.items():
        for op, rule in [("OP1", r1), ("OP2", r2)]:
            g = grid_rows(*BL[("aminer18_train", ny)], rule, mode)
            gg = pd.DataFrame([(th, *list(aggregate(x).values())[:3]) for th, x in g.groupby("theta")], columns=["theta", "P", "R", "F1"])
            grids.append(gg.assign(variant=v, op=op)); th = pick_theta(gg, op)
            for k in data:
                blocks, inits = BL[(k, ny)]
                rows = [score_block(n, Bk.b.label, attach_block(Bk, inits[n], th, DELTA, mode, COAUTHOR_RULES[rule]), variant=v, op=op, dataset=k)
                        for n, Bk in blocks.items()]
                per += rows; sel.append(dict(dataset=k, variant=v, op=op, theta=th, **aggregate(pd.DataFrame(rows))))
        print(f"{v}: done")
    for k, (d, p) in data.items():
        blocks, inits = BL[(k, False)]
        for v, labf in [("Coauthor merge instead of Stage 5", lambda n, Bk: simple_coauthor_merge(Bk.b, p.get(n) or "", inits[n])),
                        ("After Stage 4", lambda n, Bk: inits[n])]:
            rows = [score_block(n, Bk.b.label, labf(n, Bk), variant=v, op="-", dataset=k) for n, Bk in blocks.items()]
            per += rows; sel.append(dict(dataset=k, variant=v, op="-", theta=np.nan, **aggregate(pd.DataFrame(rows))))
    P = pd.DataFrame(per); S = pd.DataFrame(sel)
    bt = []
    for k in data:
        for op in ["OP1", "OP2"]:
            full = P[(P.dataset == k) & (P.variant == "Full method") & (P.op == op)]
            for (v, o), x in P[P.dataset == k].groupby(["variant", "op"]):
                if o in (op, "-"):
                    bt.append(dict(dataset=k, op=op, variant=v, **bootstrap(full, x)))
    S.to_csv(OUT / "ablation.csv", index=False); P.to_csv(OUT / "ablation_per_block.csv", index=False)
    pd.DataFrame(bt).to_csv(OUT / "ablation_bootstrap.csv", index=False)
    pd.concat(grids).to_csv(OUT / "ablation_theta_grid_training.csv", index=False)
    print(S.round(4).to_string(index=False))


def cmd_sensitivity(args):
    rows = []
    for k in ["aminer18_train", "aminer18_test"]:
        d, p = load(args, k); st = store_for(args, [d])
        blocks, inits = prepare_blocks(d, p, stage4_labels(d, p, st), st)
        for src, f in [("none", 1.0)] + [(s, f) for s in ["coauthor", "affiliation", "venue", "title"] for f in (0.8, 1.2)]:
            for op, cfg in OPERATING_POINTS.items():
                r = [score_block(n, Bk.b.label, attach_block(Bk, inits[n], cfg["theta"], DELTA, "NOSPEC", COAUTHOR_RULES[cfg["rule"]], scaled_masses(src, f)))
                     for n, Bk in blocks.items()]
                rows.append(dict(dataset=k, source=src, factor=f, op=op, **aggregate(pd.DataFrame(r))))
    R = pd.DataFrame(rows); R.to_csv(OUT / "mass_sensitivity.csv", index=False); print(R.round(4).to_string(index=False))


def cmd_missing(args):
    base, persons = load(args, "aminer18_test"); st = store_for(args, [base]); rows = []
    for field in ["affiliation", "coauthors"]:
        for frac in [0.1, 0.2, 0.3, 0.5]:
            d = base.copy(); drop = np.random.default_rng(42).random(len(d)) < frac
            if field == "affiliation":
                d.loc[drop, "affiliation"] = ""
            else:
                d["coauthors"] = [[] if dr else list(c) for c, dr in zip(d.coauthors, drop)]
            _, _, r = run_dataset(d, persons, st)
            for s, x in pd.DataFrame(r).groupby("setting", sort=False):
                rows.append(dict(field=field, fraction=frac, setting=s, **aggregate(x)))
    R = pd.DataFrame(rows); R.to_csv(OUT / "missing_metadata.csv", index=False); print(R.round(4).to_string(index=False))


def cmd_runtime(args):
    from tkb_and.stages import stages_1_4
    d, persons = load(args, "aminer18_test"); st = store_for(args, [d]); rows = []; s4 = {}
    for n, b in d.groupby("name", sort=True):
        b = b.sort_values("paper", kind="mergesort").reset_index(drop=True)
        tracemalloc.start(); t1 = time.time(); s4[n] = stages_1_4(b, persons.get(n) or "", st)["S4"]
        t = time.time() - t1; _, m = tracemalloc.get_traced_memory(); tracemalloc.stop()
        rows.append(dict(name=n, n=len(b), sec_stages_1_4=t, peak_mb_stages_1_4=m / 2 ** 20))
    blocks, inits = prepare_blocks(d, persons, s4, st); cfg = OPERATING_POINTS["OP2"]
    for r in rows:
        Bk = blocks[r["name"]]
        tracemalloc.start(); t1 = time.time(); attach_block(Bk, inits[r["name"]], cfg["theta"], DELTA, "NOSPEC", COAUTHOR_RULES[cfg["rule"]])
        r["sec_stage5"] = time.time() - t1; _, m = tracemalloc.get_traced_memory(); tracemalloc.stop(); r["peak_mb_stage5"] = m / 2 ** 20
    R = pd.DataFrame(rows); R.to_csv(OUT / "runtime_per_block.csv", index=False)
    print("total s", round((R.sec_stages_1_4 + R.sec_stage5).sum(), 1), "| log-log slope",
          round(np.polyfit(np.log(R.n), np.log(R.sec_stages_1_4 + R.sec_stage5), 1)[0], 2))


def cmd_mhcf(args):
    import re
    d, persons = load(args, "arnetminer"); st = store_for(args, [d])
    _, _, rows = run_dataset(d, persons, st)
    P = pd.DataFrame(rows); mh = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "mhcf_arnetminer_per_name.csv")
    key = lambda s: re.sub(r"publications$", "", re.sub(r"[^a-z]", "", str(s).lower()))
    mh["k"] = mh.name.map(key); out = []
    for op in ["OP1", "OP2"]:
        x = P[P.setting == op].copy(); x["k"] = x.name.map(key); x["F1n"] = per_name_f1(x)
        j = x.merge(mh, on="k"); dlt = j.F1n.to_numpy() - j.pF1.to_numpy()
        idx = np.random.default_rng(42).integers(0, len(j), (5000, len(j))); bd = np.nanmean(dlt[idx], 1)
        out.append(dict(op=op, names=len(j), TKB_F1_mean_per_name=np.nanmean(j.F1n), MHCF_F1_mean_per_name=j.pF1.mean(),
                        diff_lo=np.nanpercentile(bd, 2.5), diff_hi=np.nanpercentile(bd, 97.5), better=int((dlt > 0).sum()), worse=int((dlt < 0).sum())))
    R = pd.DataFrame(out); R.to_csv(OUT / "mhcf_comparison.csv", index=False); print(R.round(4).to_string(index=False))


def cmd_blocks(args):
    B = Path("blocks"); B.mkdir(exist_ok=True)
    for k in ["aminer18_train", "aminer18_test", "arnetminer", "kisti", "lagos", "lagos_sample"]:
        try:
            d, _ = load(args, k)
        except Exception as e:  # a dataset path not given
            print(f"skip {k}: {e}"); continue
        names = sorted(d.name.unique()); (B / f"{k}.txt").write_text("\n".join(names) + "\n")
        print(f"{k}: {len(names)} blocks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["main", "ablation", "sensitivity", "missing", "runtime", "mhcf", "blocks"])
    ap.add_argument("--data", choices=["aminer18", "arnetminer", "kisti", "lagos"])
    ap.add_argument("--aminer-zip"); ap.add_argument("--arnetminer-dir"); ap.add_argument("--kisti"); ap.add_argument("--kisti-profile")
    ap.add_argument("--lagos"); ap.add_argument("--emb", help="folder with title_*.npz and venue_*.npz caches")
    ap.add_argument("--budget", type=float, default=1.0, help="maximum OpenAI cost in USD for missing vectors")
    ap.add_argument("--retune", action="store_true")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)
