"""Loaders that turn each benchmark into one table with a row per author mention:
name (block), paper, label (true author), title, coauthors (list), affiliation, venue, year (float, NaN if missing).

The second returned value maps each block to the person name that is removed from the coauthor lists (None when the
block has no person name, as in S2AND and LAGOS-AND).
"""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def txt(v):
    x = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    return "" if x.lower() in {"nan", "none", "null", "has abstract", "no abstract"} else x


def co_list(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        L = list(v)
    else:
        s = txt(v)
        try:
            L = json.loads(s) if s.startswith("[") else [x for x in s.split(";")]
        except Exception:
            L = [x for x in s.split(";")]
    return [str(x).strip() for x in L if str(x).strip() and str(x).strip().lower() != "nan"]


def year_int(v):
    try:
        y = int(float(v)); return y if 1800 < y < 2100 else 0
    except Exception:
        return 0


def _finish(d):
    d = d.copy()
    d["year"] = d.year.astype(float).where(d.year.astype(float) > 0, np.nan)
    d["coauthors"] = d.coauthors.map(list)
    d = d.reset_index(drop=True)
    assert not d.duplicated(["name", "paper"]).any(), "duplicate publications in a block"
    return d


# ---------- AMiner-18 (KDD 2018 name disambiguation benchmark, na-data-kdd18.zip) ----------
def load_aminer18(zip_path, workdir="am18"):
    """Returns (train_df, test_df, persons): the 100 training names drawn with seed 42 from the 500 training names, and
    the 100 official test names. Authors with fewer than 5 publications are removed (official evaluation rule)."""
    workdir = Path(workdir); found = {}
    with zipfile.ZipFile(zip_path) as z:
        for w in ["pubs_raw.json", "name_to_pubs_test_100.json", "name_to_pubs_train_500.json"]:
            hit = [n for n in z.namelist() if n.endswith("/" + w) or n == w]
            z.extract(hit[0], workdir); found[w] = workdir / hit[0]
    pubs = json.load(open(found["pubs_raw.json"], encoding="utf-8"))
    test_n2p = json.load(open(found["name_to_pubs_test_100.json"], encoding="utf-8"))
    train_n2p = json.load(open(found["name_to_pubs_train_500.json"], encoding="utf-8"))
    norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())

    def build(n2p, names):
        recs = []
        for name in names:
            for aid, plist in n2p[name].items():
                if len(plist) < 5:
                    continue
                for p in plist:
                    pid, order = p.rsplit("-", 1); order = int(order)
                    paper = pubs.get(pid)
                    if paper is None or "authors" not in paper or order >= len(paper["authors"]):
                        continue
                    au = paper["authors"]
                    try:
                        yr = int(paper.get("year"))
                    except (TypeError, ValueError):
                        yr = None
                    if yr is not None and not (1900 <= yr <= 2030):
                        yr = None
                    recs.append({"name": name, "paper": p, "label": aid, "year": yr,
                                 "title": str(paper.get("title") or ""), "venue": str(paper.get("venue") or ""),
                                 "affiliation": str(au[order].get("org") or ""),
                                 "coauthors": [norm(a.get("name", "")) for k, a in enumerate(au) if k != order and str(a.get("name", "")).strip()]})
        d = pd.DataFrame(recs)
        d["year"] = pd.to_numeric(d.year, errors="coerce")
        return d.reset_index(drop=True)
    test_names = sorted(test_n2p)
    train_names = sorted(np.random.default_rng(42).choice(sorted(train_n2p), size=100, replace=False).tolist())
    train, test = build(train_n2p, train_names), build(test_n2p, test_names)
    persons = {n: n for n in train_names + test_names}
    return train, test, persons


# ---------- AMiner-12 / ArnetMiner (one CSV per name) ----------
def load_arnetminer(folder):
    """All CSV files of the folder (109 names); columns Title, Co_authors, Affiliation, Conference, Year, label."""
    rows = []
    for f in sorted(Path(folder).glob("*.csv")):
        d = pd.read_csv(f)
        for i, r in enumerate(d.itertuples()):
            rows.append({"name": f.stem, "paper": f"{i:05d}", "label": str(r.label), "title": txt(r.Title),
                         "coauthors": co_list(r.Co_authors), "affiliation": txt(r.Affiliation), "venue": txt(r.Conference),
                         "year": year_int(r.Year)})
    d = _finish(pd.DataFrame(rows))
    return d, {n: n for n in d.name.unique()}


# ---------- S2AND (KISTI) ----------
def load_s2and(parquet_path, block_profile_csv=None):
    """Prepared S2AND table (block_id, source_record_id, true_author_id, title, coauthors_json, affiliation, venue,
    year). With a block profile, only blocks marked eligible are kept (738 blocks for KISTI)."""
    d = pd.read_parquet(parquet_path); d["block_id"] = d.block_id.astype(str)
    if block_profile_csv is not None:
        bp = pd.read_csv(block_profile_csv)
        elig = set(bp.loc[bp["eligible_for_frozen_e4"].astype(str).str.strip().str.lower().isin(["true", "1"]), "block_id"].astype(str))
        d = d[d.block_id.isin(elig)]
    out = pd.DataFrame({"name": d.block_id, "paper": d.source_record_id.astype(str).str.zfill(12), "label": d.true_author_id.astype(str),
                        "title": d.title.map(txt), "coauthors": d.coauthors_json.map(co_list), "affiliation": d.affiliation.map(txt),
                        "venue": d.venue.map(txt), "year": d.year.map(year_int)})
    out = _finish(out)
    return out, {n: None for n in out.name.unique()}


# ---------- LAGOS-AND (block-trimmed release, test split) ----------
def load_lagos(parquet_path, sample=False):
    """Blocks of the test split with at least 5 publications and 2 authors (7,914 blocks). sample=True returns the
    1,000 blocks drawn with seed 42 that are used to choose theta under the re-tuned protocol."""
    d = pd.read_parquet(parquet_path)
    d = d[d.source_split.astype(str).str.strip() == "0"].copy(); d["block_id"] = d.block_id.astype(str)
    st = d.groupby("block_id").agg(n=("paper_id", "size"), a=("true_author_id", "nunique"))
    ok = sorted(st[(st.n >= 5) & (st.a >= 2)].index)
    keep = set(np.random.default_rng(42).choice(ok, 1000, replace=False)) if sample else set(ok)
    d = d[d.block_id.isin(keep)]
    out = pd.DataFrame({"name": d.block_id, "paper": d.source_record_id.astype(str), "label": d.true_author_id.astype(str),
                        "title": d.title.map(txt), "coauthors": d.coauthors_json.map(co_list), "affiliation": d.affiliation.map(txt),
                        "venue": d.venue.map(txt), "year": d.year.map(year_int)})
    out = _finish(out)
    return out, {n: None for n in out.name.unique()}
