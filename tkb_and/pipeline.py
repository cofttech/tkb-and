"""End-to-end runs of TKB-AND on a dataset of name blocks."""
import numpy as np

from .metrics import score_block
from .stage5 import COAUTHOR_RULES, MASSES, attach_block, prepare_blocks
from .stages import stages_1_4, stages_noyear

# operating points chosen on the 100 AMiner training names (transfer protocol)
OPERATING_POINTS = {"OP1": {"rule": "TW_HARD+CN", "theta": 0.66},    # high precision
                    "OP2": {"rule": "TW_SOFT+CN", "theta": 0.38}}    # best F1
DELTA = 0.2
MODE = "NOSPEC"


def stage4_labels(df, persons, store, noyear=False):
    out = {}
    for name, b in df.groupby("name", sort=True):
        b = b.sort_values("paper", kind="mergesort").reset_index(drop=True)
        p = persons.get(name) or ""
        out[name] = stages_noyear(b, p, store) if noyear else stages_1_4(b, p, store)["S4"]
    return out


def run_block(Bk, init, op="OP2", theta=None, rule=None, mode=MODE, masses=MASSES, log=None):
    cfg = OPERATING_POINTS[op]
    r = COAUTHOR_RULES[rule or cfg["rule"]]
    return attach_block(Bk, init, cfg["theta"] if theta is None else theta, DELTA, mode, r, masses, log)


def run_dataset(df, persons, store, ops=("OP1", "OP2"), thetas=None, blocks=None, log=None):
    """Returns (blocks, inits, labels) with labels[op][name] -> cluster labels, and per-block score rows."""
    if blocks is None:
        blocks, inits = prepare_blocks(df, persons, stage4_labels(df, persons, store), store)
    else:
        blocks, inits = blocks
    labels, rows = {}, []
    for n, Bk in blocks.items():
        rows.append(score_block(n, Bk.b.label, inits[n], setting="Stage 4"))
    for op in ops:
        th = (thetas or {}).get(op)
        labels[op] = {n: run_block(Bk, inits[n], op, th, log=log) for n, Bk in blocks.items()}
        rows += [score_block(n, Bk.b.label, labels[op][n], setting=op) for n, Bk in blocks.items()]
    return (blocks, inits), labels, rows
