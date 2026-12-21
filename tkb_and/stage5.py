"""Stage 5: cluster knowledge base (KB) and Dempster-Shafer evidence combined with Yager's rule.

For two clusters A and C of one name block, four sources give masses to S (same author), D (different authors) and
Theta (unknown). Missing evidence gives all its mass to Theta. Two clusters merge when Bel(S) >= theta,
Bel(D) <= delta, and the coauthor or the affiliation source supports S.
"""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .text import (aff_cosine, aff_tokens, clean_optional_text, components, name_key, name_match_matrix, name_parts,
                   unit, venue_norm, venue_text)

# weights of the coauthor variant layers
LEVEL_W = {"exact": 1.0, "close": 0.75, "loose": 0.4}
# masses of the four sources (set from domain knowledge, fixed for all datasets)
MASSES = dict(co_max=0.8, co_sat=2.0,
              aff={"exact": 0.6, "close": 0.5, "loose": 0.3}, aff_far_factor=0.5, aff_conf_D=0.5, aff_conf_cos=0.3,
              ven={"exact": 0.3, "loose": 0.15},
              top_hi=0.6, top_lo=0.45, top_far=0.25, top_S_hi=0.3, top_S_lo=0.15, top_D=0.3)
# temporal coauthor weight (by the smallest year gap of the shared coauthor) and common-name weight
COAUTHOR_RULES = {"NONE": None,
                  "TW_SOFT": dict(tw=dict(mid=0.5, far=0.25), cn=None),
                  "TW_HARD": dict(tw=dict(mid=0.25, far=0.0), cn=None),
                  "TW_SOFT+CN": dict(tw=dict(mid=0.5, far=0.25), cn=0.5),
                  "TW_HARD+CN": dict(tw=dict(mid=0.25, far=0.0), cn=0.5),
                  "CN_ONLY": dict(tw=dict(mid=1.0, far=1.0), cn=0.5)}
COMMON_NAME_BLOCKS = 3   # a coauthor name key found in more than 3 blocks of the dataset is common


def yager(ms):
    """Combine (S, D, Theta) mass triples with Yager's rule: the conflict goes to Theta."""
    b, n, t = ms[0]
    for b2, n2, t2 in ms[1:]:
        k = b * n2 + n * b2
        b, n, t = b * b2 + b * t2 + t * b2, n * n2 + n * t2 + t * n2, t * t2 + k
    return b, n, t


class Block:
    """Per-block data used by the cluster KB: coauthor names and layers, affiliations by year, venues, titles."""

    def __init__(self, person, b, init_lab, store):
        self.name, self.b = person, b
        me = name_parts(person)
        co_lists = []
        for l in b.coauthors:
            keep = []
            for x in l:
                p = name_parts(x)
                if p is None or (me is not None and (p == me or (p[2], p[1], p[0]) == me)):
                    continue
                keep.append(x)
            co_lists.append(sorted(set(keep)))
        names = sorted({x for l in co_lists for x in l})
        self.nidx = {x: i for i, x in enumerate(names)}
        self.names = names
        self.p_names = [frozenset(self.nidx[x] for x in l) for l in co_lists]
        keys = [name_key(x) for x in names]
        kid = {}
        self.key_of = np.array([kid.setdefault(k, len(kid)) for k in keys], dtype=np.int64)
        Ml = name_match_matrix(names, "plus") if names else np.zeros((0, 0), bool)
        self.loose_nb = [frozenset(np.where(Ml[i])[0].tolist()) for i in range(len(names))]
        df = Counter()                       # specificity (not used by the final method: mode NOSPEC)
        for g in np.unique(init_lab):
            ks = {self.key_of[j] for i in np.where(init_lab == g)[0] for j in self.p_names[i]}
            df.update(ks)
        self.spec = np.array([1.0 / (1.0 + math.log2(max(1, df[self.key_of[j]]))) for j in range(len(names))])
        affs = [clean_optional_text(a) for a in b.affiliation]
        da = sorted({a for a in affs if a})
        aidx = {a: i for i, a in enumerate(da)}
        self.p_aff = np.array([aidx.get(a, -1) for a in affs])
        if da:
            self.AS = aff_cosine([aff_tokens(a, False) for a in da]); np.fill_diagonal(self.AS, 1.0)
            self.AG = aff_cosine([aff_tokens(a, True) for a in da]); np.fill_diagonal(self.AG, 1.0)
            ii, jj = np.where(np.triu(self.AS >= 0.8 - 1e-9, 1))
            self.acomp = components(len(da), list(zip(ii.tolist(), jj.tolist())))
        else:
            self.AS = self.AG = np.zeros((0, 0))
            self.acomp = np.zeros(0, dtype=np.int64)
        yrs = b.year.to_numpy(dtype=float)
        self.p_year = np.where(np.isnan(yrs), -9999, yrs).astype(np.int64)
        vs = [clean_optional_text(v) for v in b.venue]
        dv = sorted({v for v in vs if venue_text(v)})
        vidx = {v: i for i, v in enumerate(dv)}
        self.p_ven = np.array([vidx.get(v, -1) for v in vs])
        if dv:
            V = unit(store.venue_vecs(dv)); S = V @ V.T
            nm = [venue_norm(v) for v in dv]
            same = np.array([[a == c for c in nm] for a in nm])
            self.VLEV = np.where((S >= 0.98) | same, 2, np.where(S >= 0.95, 1, 0))
        else:
            self.VLEV = np.zeros((0, 0), int)
        has_t = np.array([bool(clean_optional_text(t)) for t in b.title])
        T = unit(store.title_vecs(b.title).astype(np.float32)); T[~has_t] = 0
        self.T = T
        self.gcount = np.zeros(len(names), dtype=np.int64)   # set by prepare_blocks (number of blocks with the name)

    def profile(self, idx):
        """KB profile of a cluster (positions of its publications), rebuilt after every merge."""
        names = frozenset().union(*[self.p_names[i] for i in idx])
        ya = sorted({(int(self.p_year[i]), int(self.p_aff[i])) for i in idx if self.p_aff[i] >= 0 and self.p_year[i] > -9999})
        ven = sorted({int(self.p_ven[i]) for i in idx if self.p_ven[i] >= 0})
        c = self.T[idx].sum(0); nr = np.linalg.norm(c)
        kyr = defaultdict(set)               # years in which each coauthor (by name key) appears in the cluster
        for i in idx:
            y = int(self.p_year[i])
            if y > -9999:
                for j in self.p_names[i]:
                    kyr[int(self.key_of[j])].add(y)
        return {"idx": list(idx), "names": names, "keys": {int(self.key_of[j]) for j in names},
                "loose": frozenset().union(*[self.loose_nb[j] for j in names]) if names else frozenset(),
                "ya_y": np.array([y for y, _ in ya]), "ya_a": np.array([a for _, a in ya]),
                "ven": np.array(ven, dtype=int), "cent": c / nr if nr > 0 else None,
                "acomp": {int(self.acomp[a]) for _, a in ya},
                "years": {int(self.p_year[i]) for i in idx if self.p_year[i] > -9999}, "kyr": kyr}


def _gapw(gap, tw):
    if gap <= 2:
        return 1.0
    return tw["mid"] if gap <= 4 else tw["far"]


def coauthor_weight(B, A, C, j, lev, rule):
    """Temporal weight (smallest year gap of the shared coauthor on the two sides) x common-name weight."""
    if rule is None:
        return 1.0
    k = int(B.key_of[j])
    ya = A["kyr"].get(k, set())
    if lev in ("exact", "close"):
        yc = C["kyr"].get(k, set())
    else:
        yc = set()
        for j2 in B.loose_nb[j] & C["names"]:
            yc |= C["kyr"].get(int(B.key_of[j2]), set())
    w = 1.0 if (not ya or not yc) else _gapw(min(abs(a - c) for a in ya for c in yc), rule["tw"])
    if rule.get("cn") is not None and B.gcount[j] > COMMON_NAME_BLOCKS:
        w *= rule["cn"]
    return w


def evidence(B, A, C, mode="NOSPEC", rule=None, masses=MASSES):
    """Masses of the four sources for clusters A and C, Bel(S), Bel(D), the anchor condition, and a short reason.

    mode may add NO_VARIANTS (exact values only), NO_TIME (affiliations compared in any year, no D), SUM (plain sum
    of the masses instead of Yager's rule)."""
    M = masses
    use_var = "NO_VARIANTS" not in mode
    use_spec = "NOSPEC" not in mode
    s, shared = 0.0, []
    for j in A["names"]:
        if j in C["names"]:
            lev = "exact"
        elif use_var and B.key_of[j] in C["keys"]:
            lev = "close"
        elif use_var and j in C["loose"]:
            lev = "loose"
        else:
            continue
        s += LEVEL_W[lev] * (B.spec[j] if use_spec else 1.0) * coauthor_weight(B, A, C, j, lev, rule); shared.append((lev, j))
    if shared:
        m_co = (M["co_max"] * min(1.0, s / M["co_sat"]), 0.0)
        why_co = "; ".join(f"{B.names[j]}[{lev}]" for lev, j in shared[:4]) + (f" (+{len(shared) - 4})" if len(shared) > 4 else "")
    else:
        m_co, why_co = (0.0, 0.0), "no shared coauthor"
    m_af, why_af = (0.0, 0.0), "no affiliation to compare"
    if len(A["ya_y"]) and len(C["ya_y"]):
        ra, rc = A["ya_a"][:, None], C["ya_a"][None, :]
        S = B.AS[ra, rc]
        G = B.AG[ra, rc]
        dy = np.abs(A["ya_y"][:, None] - C["ya_y"][None, :])
        lev_of = lambda x: "exact" if x >= 0.999 else ("close" if x >= 0.9 else ("loose" if x >= 0.8 else None))
        if "NO_TIME" in mode:
            best = lev_of(S.max())
            m_af = (M["aff"][best], 0.0) if best else (0.0, 0.0)
            why_af = f"affiliation match in any year [{best}]" if best else "no affiliation match"
        else:
            near = dy <= 1
            bn = S[near].max() if near.any() else 0.0
            bf = S[~near].max() if (~near).any() else 0.0
            ln, lf = lev_of(bn), lev_of(bf)
            if not use_var:
                ln = ln if ln == "exact" else None; lf = lf if lf == "exact" else None
            same_y = dy == 0
            if ln:
                ys = sorted({int(A["ya_y"][i]) for i, j in zip(*np.where(near & (S >= bn - 1e-9)))})
                m_af, why_af = (M["aff"][ln], 0.0), f"same/adjacent-year match [{ln}] in {ys[:3]}"
            elif same_y.any() and G[same_y].max() < M["aff_conf_cos"]:
                ys = sorted({int(y) for y in A["ya_y"][np.where(same_y)[0]]})
                m_af, why_af = (0.0, M["aff_conf_D"]), f"different affiliations in the same year(s) {ys[:3]}"
            elif lf:
                m_af, why_af = (M["aff"][lf] * M["aff_far_factor"], 0.0), f"match only in far years [{lf}]"
            else:
                why_af = "no match, no same-year conflict"
    m_ve, why_ve = (0.0, 0.0), "no shared venue"
    if len(A["ven"]) and len(C["ven"]):
        lv = B.VLEV[A["ven"][:, None], C["ven"][None, :]].max()
        if lv == 2:
            m_ve, why_ve = (M["ven"]["exact"], 0.0), "shared venue [exact/close]"
        elif lv == 1 and use_var:
            m_ve, why_ve = (M["ven"]["loose"], 0.0), "shared venue [loose]"
    m_to, why_to = (0.0, 0.0), "no titles"
    if A["cent"] is not None and C["cent"] is not None:
        c = float(A["cent"] @ C["cent"])
        if c >= M["top_hi"]:
            m_to = (M["top_S_hi"], 0.0)
        elif c >= M["top_lo"]:
            m_to = (M["top_S_lo"], 0.0)
        elif c < M["top_far"]:
            m_to = (0.0, M["top_D"])
        why_to = f"title cosine {c:.2f}"
    ms = [(x[0], x[1], 1.0 - x[0] - x[1]) for x in [m_co, m_af, m_ve, m_to]]
    if "SUM" in mode:
        bel_s = min(1.0, sum(m[0] for m in ms)); bel_d = min(1.0, sum(m[1] for m in ms))
    else:
        bel_s, bel_d, _ = yager(ms)
    anchor = m_co[0] > 0 or m_af[0] > 0
    return bel_s, bel_d, anchor, {"co": m_co, "aff": m_af, "ven": m_ve, "title": m_to,
                                  "why": f"CO {why_co} | AFF {why_af} | VEN {why_ve} | TITLE {why_to}"}


def candidate(A, C):
    """Pruning only: a pair can merge only if coauthor or affiliation evidence can give S."""
    return bool(A["names"] & C["names"]) or bool(A["keys"] & C["keys"]) or bool(A["loose"] & C["names"]) \
        or bool(A["acomp"] & C["acomp"])


def attach_block(B, init_lab, theta, delta=0.2, mode="NOSPEC", rule=None, masses=MASSES, log=None):
    """Pass A: single publications join their best multi-publication cluster. Pass B: clusters merge, strongest pairs
    first, with the KB profiles rebuilt after every round, until no pair satisfies the merge condition."""
    ev_ = lambda a, c: evidence(B, a, c, mode, rule, masses)
    groups = defaultdict(list)
    for i, g in enumerate(init_lab):
        groups[int(g)].append(i)
    prof = {g: B.profile(ix) for g, ix in groups.items()}
    big = [g for g, ix in groups.items() if len(ix) > 1]
    singles = [g for g, ix in groups.items() if len(ix) == 1]
    moves = {}
    for s_ in singles:
        best = None
        for g in big:
            if not candidate(prof[s_], prof[g]):
                continue
            bs, bd, anc, ev = ev_(prof[s_], prof[g])
            if anc and bs >= theta and bd <= delta and (best is None or bs > best[0]):
                best = (bs, bd, g, ev)
        if best:
            moves[s_] = best
    for s_, (bs, bd, g, ev) in moves.items():
        groups[g] += groups.pop(s_)
        if log is not None:
            log.append({"block": B.name, "pass": "A", "from": s_, "to": g, "bel_S": round(bs, 3), "bel_D": round(bd, 3), "why": ev["why"]})
    prof = {g: B.profile(ix) for g, ix in groups.items()}
    rnd, cache = 0, {}
    while True:
        rnd += 1
        keys = sorted(groups)
        cand = []
        for a_i, a in enumerate(keys):
            for c in keys[a_i + 1:]:
                if (a, c) not in cache:
                    cache[(a, c)] = ev_(prof[a], prof[c]) if candidate(prof[a], prof[c]) else None
                r = cache[(a, c)]
                if r is not None:
                    bs, bd, anc, ev = r
                    if anc and bs >= theta and bd <= delta:
                        cand.append((bs, -bd, a, c, ev))
        if not cand:
            break
        cand.sort(key=lambda x: (-x[0], x[1]))
        used = set()
        for bs, nbd, a, c, ev in cand:
            if a in used or c in used:
                continue
            used |= {a, c}
            if log is not None:
                log.append({"block": B.name, "pass": f"B{rnd}", "from": c, "to": a, "bel_S": round(bs, 3), "bel_D": round(-nbd, 3), "why": ev["why"]})
            groups[a] += groups.pop(c)
        for g in used:
            if g in groups:
                prof[g] = B.profile(groups[g])
        for g in list(prof):
            if g not in groups:
                del prof[g]
        cache = {k: v for k, v in cache.items() if k[0] not in used and k[1] not in used}
    lab = np.empty(len(init_lab), dtype=np.int64)
    for k, (g, ix) in enumerate(sorted(groups.items())):
        lab[ix] = k
    return lab


def prepare_blocks(blocks_df, persons, s4_labels, store):
    """Build a Block for every name block and the common-name counts of the dataset."""
    blocks, inits = {}, {}
    for name, b in blocks_df.groupby("name", sort=True):
        b = b.sort_values("paper", kind="mergesort").reset_index(drop=True)
        _, init = np.unique(s4_labels[name], return_inverse=True)
        Bk = Block(persons.get(name) or "", b, init, store)
        Bk.name = name
        blocks[name], inits[name] = Bk, init
    kb = defaultdict(set)
    for name, Bk in blocks.items():
        for x in Bk.names:
            kb[name_key(x)].add(name)
    for Bk in blocks.values():
        Bk.gcount = np.array([len(kb[name_key(x)]) for x in Bk.names], dtype=np.int64)
    return blocks, inits


def scaled_masses(source, factor):
    """Masses with those of one source (S and D) multiplied by a factor, for the sensitivity analysis."""
    m = copy.deepcopy(MASSES)
    if source == "coauthor":
        m["co_max"] = min(1.0, m["co_max"] * factor)
    elif source == "affiliation":
        m["aff"] = {k: min(1.0, v * factor) for k, v in m["aff"].items()}; m["aff_conf_D"] = min(1.0, m["aff_conf_D"] * factor)
    elif source == "venue":
        m["ven"] = {k: min(1.0, v * factor) for k, v in m["ven"].items()}
    elif source == "title":
        for k in ["top_S_hi", "top_S_lo", "top_D"]:
            m[k] = min(1.0, m[k] * factor)
    return m
