"""Text normalisation, name matching (improved MHCF rule) and affiliation similarity."""
import itertools
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# words removed before the "clearly different affiliation" test of Stage 5
GENERIC_AFFILIATION_WORDS = set("""university univ dept department school college institute inst institution laboratory
lab labs key state national science sciences engineering technology technological research center centre china chinese
academy faculty division graduate pr prc usa road rd street st province city district applied advanced open ministry
education co ltd company corporation group program programme unit section""".split())


def clean_optional_text(value):
    x = str(value).strip()
    return "" if x.lower() in {"", "nan", "none", "null", "unknown"} else x


def ascii_lower(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def name_parts(nm):
    """'Xiao-Ming Wang' -> ('xiaoming', [], 'wang'); 'J. K. Smith' -> ('j', ['k'], 'smith')."""
    s = ascii_lower(nm)
    s = re.sub(r"(?<=[a-z])-(?=[a-z]{2})", "", s)          # join hyphenated given names
    s = re.sub(r"[^a-z]+", " ", s).split()
    if not s:
        return None
    if len(s) == 1:
        return (s[0], [], s[0])
    return (s[0], s[1:-1], s[-1])


def _first_ok(a, b):
    if a == b:
        return True
    if len(a) == 1 or len(b) == 1:
        return a[0] == b[0]
    return len(a) >= 3 and len(b) >= 3 and a[:3] == b[:3]


def _mid_ok(ma, mb):
    if not ma and not mb:
        return True
    if len(ma) != len(mb):
        return False
    return all(x == y or ((len(x) == 1 or len(y) == 1) and x[0] == y[0]) for x, y in zip(ma, mb))


def mhcf_match(pa, pb):
    """Name-fragment rule of MHCF on parsed names."""
    return pa[2] == pb[2] and _first_ok(pa[0], pb[0]) and _mid_ok(pa[1], pb[1])


def name_match_matrix(names, mode="plus", block_name=None):
    """Boolean names x names matrix: which coauthor strings denote the same person.

    mode 'plus': MHCF rule, also with swapped name order; an initial matches a full first name only when the initial
    has a single full form in the block; two different full first names never match.
    """
    k = len(names)
    M = np.eye(k, dtype=bool)
    parts = [name_parts(x) for x in names]
    if mode == "exact":
        return M
    swapped = [(p[2], p[1], p[0]) if p else None for p in parts]
    full_of = defaultdict(set)
    if mode == "plus":
        for p in parts + swapped:
            if p and len(p[0]) > 1:
                full_of[(p[0][0], p[2])].add(p[0])
    by_last = defaultdict(set)
    for i, p in enumerate(parts):
        if p:
            by_last[p[2]].add(i)
            if mode == "plus":
                by_last[p[0]].add(i)
    cand_pairs = set()
    for ids in by_last.values():
        cand_pairs.update(itertools.combinations(sorted(ids), 2))
    for i, j in cand_pairs:
        cands = [(parts[i], parts[j])]
        if mode == "plus":
            cands += [(swapped[i], parts[j]), (parts[i], swapped[j])]
        ok = False
        for pa, pb in cands:
            if mhcf_match(pa, pb):
                if mode == "plus" and pa[0] != pb[0] and (len(pa[0]) == 1 or len(pb[0]) == 1):
                    if len(full_of[(pa[0][0], pa[2])]) > 1:
                        continue
                if mode == "plus" and pa[0] != pb[0] and len(pa[0]) > 1 and len(pb[0]) > 1:
                    continue
                ok = True
                break
        M[i, j] = M[j, i] = ok
    return M


def name_key(nm):
    """Order-free full-name key ('close' variant layer)."""
    p = name_parts(nm)
    if p is None:
        return None
    return " ".join(sorted([p[0]] + p[1] + [p[2]]))


def aff_tokens(s, generic):
    toks = [t for t in re.findall(r"[a-z0-9]+", ascii_lower(s)) if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    if generic:
        toks = [t for t in toks if t not in GENERIC_AFFILIATION_WORDS]
    return toks


def aff_cosine(token_lists):
    """Cosine similarity of token-count vectors; diagonal set to 0."""
    vocab = {}
    r, c, v = [], [], []
    for i, toks in enumerate(token_lists):
        for t, n_ in Counter(toks).items():
            r.append(i); c.append(vocab.setdefault(t, len(vocab))); v.append(float(n_))
    n = len(token_lists)
    if not vocab:
        return np.zeros((n, n))
    X = csr_matrix((v, (r, c)), shape=(n, len(vocab))).toarray()
    nr = np.linalg.norm(X, axis=1, keepdims=True); nr[nr == 0] = 1
    X = X / nr
    S = X @ X.T
    np.fill_diagonal(S, 0)
    return S


def components(k, pairs):
    if not pairs:
        return np.arange(k)
    a, b = zip(*pairs)
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(k, k))
    return connected_components(g, directed=False)[1]


def venue_text(v):
    v = clean_optional_text(v)
    v = re.sub(r"\d+", " ", v.lower())
    return re.sub(r"\s+", " ", v).strip()


def venue_norm(v):
    return " ".join(re.sub(r"[^a-z ]+", " ", venue_text(v)).split())


def unit(X):
    nr = np.linalg.norm(X, axis=1, keepdims=True); nr[nr == 0] = 1
    return X / nr
