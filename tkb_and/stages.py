"""Stages 1-4: precise clusters from joint coauthor and affiliation rules, starting within each publication year."""
import numpy as np

from .text import aff_cosine, aff_tokens, clean_optional_text, components, name_match_matrix, name_parts, unit, venue_text

S1_T, S2_T, S3_T = 0.8, 0.8, 0.8     # affiliation cosine of the joint rules of Stages 1, 2 and 3
S4_AFF, S4_X = 0.7, 0.8              # Stage 4: affiliation >= 0.7, title and venue >= 0.8 (plus >= 1 shared coauthor)


def co_cache(b, person):
    """Publication x coauthor-name incidence and the improved-MHCF name matrix; the block's own name is removed."""
    me = name_parts(person) if person else None
    co_lists = []
    for l in b.coauthors:
        keep = []
        for x in l:
            if me is not None:
                p = name_parts(x)
                if p is not None and (p == me or (p[2], p[1], p[0]) == me):
                    continue
            keep.append(x)
        co_lists.append(keep)
    names = sorted({x for l in co_lists for x in l})
    nidx = {x: i for i, x in enumerate(names)}
    PN = np.zeros((len(b), len(names)), dtype=np.float32)
    for i, l in enumerate(co_lists):
        for x in l:
            PN[i, nidx[x]] = 1
    return PN, name_match_matrix(names, "plus", person)


def joint_pass_k(PN, M, C, has_aff, t, k_both):
    """Merge groups with >= k_both shared coauthors AND affiliation cosine >= t (>= 2 coauthors if an affiliation is
    missing), until nothing changes."""
    n = PN.shape[0]
    lab = np.arange(n)
    Mf = M.astype(np.float32)
    while True:
        ids, inv = np.unique(lab, return_inverse=True); K = len(ids)
        if K == 1:
            return inv
        G = np.zeros((K, n), dtype=np.float32); G[inv, np.arange(n)] = 1
        if PN.shape[1]:
            GN = (G @ PN > 0).astype(np.float32)
            S = GN @ (GN @ Mf > 0).astype(np.float32).T
            S = np.minimum(S, S.T)
        else:
            S = np.zeros((K, K), dtype=np.float32)
        mem = [np.where(inv == g)[0] for g in range(K)]
        R = np.stack([C[m].max(0) for m in mem])
        Cg = np.stack([R[:, m].max(1) for m in mem], axis=1)
        ha = np.array([has_aff[m].any() for m in mem])
        both = ha[:, None] & ha[None, :]
        ok = np.where(both, (S >= k_both) & (Cg >= t - 1e-9), S >= 2)
        np.fill_diagonal(ok, False)
        ii, jj = np.where(np.triu(ok, 1))
        if len(ii) == 0:
            return inv
        lab = components(K, list(zip(ii.tolist(), jj.tolist())))[inv]


def group_stats(lab, PN, M):
    ids, inv = np.unique(lab, return_inverse=True); K = len(ids); n = len(lab)
    G = np.zeros((K, n), dtype=np.float32); G[inv, np.arange(n)] = 1
    GN = (G @ PN > 0).astype(np.float32) if PN.shape[1] else np.zeros((K, 0), np.float32)
    GM = (GN @ M.astype(np.float32) > 0).astype(np.float32) if PN.shape[1] else GN
    mem = [np.where(inv == g)[0] for g in range(K)]
    return inv, K, GN, GM, mem


def stage2_year(lab1, yrs, PN, M, C, has_aff, t):
    """Year by year, each yearly cluster joins its best earlier cluster under the joint rule (>= 2 shared coauthors
    AND affiliation >= t; >= 2 coauthors if an affiliation is missing)."""
    n = len(lab1)
    out = -np.ones(n, dtype=np.int64); nxt = 0
    Mf = M.astype(np.float32)
    for y in sorted(set(yrs[~np.isnan(yrs)])):
        done = np.where(out >= 0)[0]
        cur = [np.where(lab1 == g)[0] for g in np.unique(lab1[yrs == y])]
        if len(done) == 0:
            for m in cur:
                out[m] = nxt; nxt += 1
            continue
        eids = np.unique(out[done]); emem = [np.where(out == e)[0] for e in eids]
        EGN = np.stack([(PN[m].sum(0) > 0) for m in emem]).astype(np.float32) if PN.shape[1] else None
        ER = np.stack([C[m].max(0) for m in emem])
        eha = np.array([has_aff[m].any() for m in emem])
        assign = []
        for m in cur:
            if PN.shape[1]:
                cgn = (PN[m].sum(0) > 0).astype(np.float32)
                s_ab = EGN @ ((cgn @ Mf) > 0).astype(np.float32)
                s_ba = ((EGN @ Mf) > 0).astype(np.float32) @ cgn
                S = np.minimum(s_ab, s_ba)
            else:
                S = np.zeros(len(eids))
            cg = ER[:, m].max(1); ha = has_aff[m].any()
            ok = np.where(eha & ha, (S >= 2) & (cg >= t - 1e-9), S >= 2)
            if ok.any():
                score = np.where(ok, S * 10 + cg, -1)
                assign.append((m, eids[int(np.argmax(score))]))
            else:
                assign.append((m, None))
        for m, e in assign:                    # decisions use the clusters as they were before year y
            if e is None:
                out[m] = nxt; nxt += 1
            else:
                out[m] = e
    for i in np.where(out < 0)[0]:             # publications without a year stay alone
        out[i] = nxt; nxt += 1
    return out


def merge_all_k(lab0, PN, M, C, has_aff, t, k_both, k_noaff=2):
    """Any two clusters merge with >= k_both shared coauthors AND affiliation >= t (>= k_noaff coauthors if an
    affiliation is missing), until nothing changes."""
    lab = lab0.copy()
    while True:
        inv, K, GN, GM, mem = group_stats(lab, PN, M)
        S = GN @ GM.T if GN.shape[1] else np.zeros((K, K), np.float32)
        S = np.minimum(S, S.T)
        R = np.stack([C[m].max(0) for m in mem])
        Cg = np.stack([R[:, m].max(1) for m in mem], axis=1)
        ha = np.array([has_aff[m].any() for m in mem])
        ok = np.where(ha[:, None] & ha[None, :], (S >= k_both) & (Cg >= t - 1e-9), S >= k_noaff)
        np.fill_diagonal(ok, False)
        ii, jj = np.where(np.triu(ok, 1))
        if len(ii) == 0:
            return inv
        lab = components(K, list(zip(ii.tolist(), jj.tolist())))[inv]


def stage4_merge(lab0, PN, M, C, has_aff, T, has_t, Vc, has_v, t_aff, x):
    """All four features must agree: >= 1 shared coauthor, affiliation >= t_aff, title and venue >= x."""
    lab = lab0.copy()
    while True:
        inv, K, GN, GM, mem = group_stats(lab, PN, M)
        if K == 1:
            return inv
        S = GN @ GM.T if GN.shape[1] else np.zeros((K, K), np.float32)
        S = np.minimum(S, S.T)
        R = np.stack([C[m].max(0) for m in mem]); Ca = np.stack([R[:, m].max(1) for m in mem], axis=1)
        RV = np.stack([Vc[m].max(0) for m in mem]); Cv = np.stack([RV[:, m].max(1) for m in mem], axis=1)
        TM = unit(np.stack([T[m][has_t[m]].mean(0) if has_t[m].any() else np.zeros(T.shape[1], np.float32) for m in mem]))
        Ct = TM @ TM.T
        ha = np.array([has_aff[m].any() for m in mem]); ht = np.array([has_t[m].any() for m in mem])
        hv = np.array([has_v[m].any() for m in mem])
        pres = (ha[:, None] & ha[None, :]) & (ht[:, None] & ht[None, :]) & (hv[:, None] & hv[None, :])
        ok = pres & (S >= 1) & (Ca >= t_aff - 1e-9) & (Ct >= x - 1e-9) & (Cv >= x - 1e-9)
        np.fill_diagonal(ok, False)
        ii, jj = np.where(np.triu(ok, 1))
        if len(ii) == 0:
            return inv
        lab = components(K, list(zip(ii.tolist(), jj.tolist())))[inv]


def _features(b, person, store):
    PN, M = co_cache(b, person)
    toks = [aff_tokens(s, False) for s in b.affiliation]
    C = aff_cosine(toks); has_aff = np.array([len(x) > 0 for x in toks])
    has_t = np.array([bool(clean_optional_text(x)) for x in b.title]); T = unit(store.title_vecs(b.title).astype(np.float32))
    has_v = np.array([bool(venue_text(x)) for x in b.venue]); V = unit(store.venue_vecs(b.venue))
    Vc = V @ V.T; Vc[~has_v, :] = 0; Vc[:, ~has_v] = 0; np.fill_diagonal(Vc, 0)
    return PN, M, C, has_aff, T, has_t, Vc, has_v


def stages_1_4(b, person, store):
    """Labels after each of Stages 1-4 for one name block (a DataFrame with title, coauthors, affiliation, venue,
    year columns; year is NaN when missing)."""
    n = len(b)
    PN, M, C, has_aff, T, has_t, Vc, has_v = _features(b, person, store)
    yrs = b.year.to_numpy(dtype=float)
    l1 = -np.ones(n, dtype=np.int64); nxt = 0
    for y in sorted(set(yrs[~np.isnan(yrs)])):           # Stage 1: inside each publication year
        idx = np.where(yrs == y)[0]
        sub = joint_pass_k(PN[idx], M, C[np.ix_(idx, idx)], has_aff[idx], S1_T, 2)
        _, sub = np.unique(sub, return_inverse=True)
        l1[idx] = sub + nxt; nxt += sub.max() + 1
    for i in np.where(np.isnan(yrs))[0]:
        l1[i] = nxt; nxt += 1
    l2 = stage2_year(l1, yrs, PN, M, C, has_aff, S2_T)                      # Stage 2
    l3 = merge_all_k(l2, PN, M, C, has_aff, S3_T, 1)                        # Stage 3
    l4 = stage4_merge(l3, PN, M, C, has_aff, T, has_t, Vc, has_v, S4_AFF, S4_X)   # Stage 4
    return {"S1": l1, "S2": l2, "S3": l3, "S4": l4}


# ---------- ablation variants ----------
def stages_noyear(b, person, store):
    """Stages 1-4 without year-based processing: the Stage-1 rule over all publications at once, no Stage 2."""
    PN, M, C, has_aff, T, has_t, Vc, has_v = _features(b, person, store)
    l1 = joint_pass_k(PN, M, C, has_aff, S1_T, 2)
    _, l1 = np.unique(l1, return_inverse=True)
    l3 = merge_all_k(l1, PN, M, C, has_aff, S3_T, 1)
    return stage4_merge(l3, PN, M, C, has_aff, T, has_t, Vc, has_v, S4_AFF, S4_X)


def simple_coauthor_merge(b, person, l4):
    """Ordinary merging instead of Stage 5: Stage-4 clusters that share >= 1 coauthor are merged."""
    PN, M = co_cache(b, person)
    toks = [aff_tokens(s, False) for s in b.affiliation]
    C = aff_cosine(toks); has_aff = np.array([len(x) > 0 for x in toks])
    return merge_all_k(l4, PN, M, C, has_aff, 0.0, 1, 1)
