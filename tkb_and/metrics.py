"""Pairwise and B-cubed scores, the two F1 aggregations used in the literature, and block-level bootstrap."""
import numpy as np
import pandas as pd


def pairwise_counts(true_labels, pred_labels):
    t = np.unique(np.asarray(true_labels).astype(str), return_inverse=True)[1]
    p = np.unique(np.asarray(pred_labels).astype(str), return_inverse=True)[1]
    cell = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(cell, (t, p), 1)
    c2 = lambda a: a * (a - 1) // 2
    tp = int(c2(cell).sum())
    pred_pairs = int(c2(cell.sum(axis=0)).sum())
    true_pairs = int(c2(cell.sum(axis=1)).sum())
    fp, fn = pred_pairs - tp, true_pairs - tp
    P = tp / (tp + fp) if (tp + fp) else 0.0
    R = tp / (tp + fn) if (tp + fn) else 0.0
    F1 = 2 * P * R / (P + R) if (P + R) else 0.0
    return P, R, F1, tp, fp, fn, cell


def b3_from_cell(cell):
    cell = cell.astype(np.float64)
    n = cell.sum()
    sp = (cell ** 2 / np.maximum(cell.sum(axis=0, keepdims=True), 1)).sum()
    sr = (cell ** 2 / np.maximum(cell.sum(axis=1, keepdims=True), 1)).sum()
    P, R = sp / n, sr / n
    F = 2 * P * R / (P + R) if P + R else 0.0
    return float(P), float(R), float(F), float(sp), float(sr)


def score_block(name, true_labels, pred_labels, **extra):
    P, R, F1, tp, fp, fn, cell = pairwise_counts(true_labels, pred_labels)
    _, _, _, sp, sr = b3_from_cell(cell)
    return dict(name=name, P=P, R=R, TP=tp, FP=fp, FN=fn, n=len(true_labels), b3_sp=sp, b3_sr=sr,
                clusters=int(len(np.unique(pred_labels))), **extra)


def per_name_f1(df):
    den = 2 * df.TP + df.FP + df.FN
    return np.where(den > 0, 2 * df.TP / np.maximum(den, 1), np.nan)


def aggregate(df):
    """Macro P (blocks with predicted pairs), macro R (blocks with true pairs), their harmonic mean, the mean of the
    per-name F1, and micro B-cubed bP, bR, bF over all publications. `no_pred_pairs` counts the blocks left out of macro P
    because no two publications were placed together; `P_zero` is macro P when these blocks count as zero."""
    P_ = np.where(df.TP + df.FP > 0, df.P, np.nan)
    R_ = np.where(df.TP + df.FN > 0, df.R, np.nan)
    mP, mR = float(np.nanmean(P_)), float(np.nanmean(R_))
    bP, bR = df.b3_sp.sum() / df.n.sum(), df.b3_sr.sum() / df.n.sum()
    return dict(P=mP, R=mR, F1_harmonic=2 * mP * mR / (mP + mR) if mP + mR else 0.0,
                F1_mean_per_name=float(np.nanmean(per_name_f1(df))),
                bP=bP, bR=bR, bF=2 * bP * bR / (bP + bR) if bP + bR else 0.0, blocks=int(len(df)),
                no_pred_pairs=int(np.isnan(P_).sum()), P_zero=float(np.nan_to_num(P_).mean()))


def bootstrap(df, other=None, n_resamples=5000, seed=42):
    """95% interval of the macro F1 (harmonic) over names resampled with replacement; with `other` (same names), the
    paired interval of the difference df - other in recall and F1."""
    names = np.array(sorted(df.name.unique()))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(names), (n_resamples, len(names)))

    def arrays(x):
        x = x.set_index("name").loc[names]
        return np.where(x.TP + x.FP > 0, x.P, np.nan).astype(float), x.R.to_numpy(float)

    def stats(P, R):
        mP = np.nanmean(P[idx], 1); mR = R[idx].mean(1)
        return mP, mR, 2 * mP * mR / (mP + mR)
    P, R = arrays(df); _, r1, f1 = stats(P, R)
    out = {"F1_lo": np.nanpercentile(f1, 2.5), "F1_hi": np.nanpercentile(f1, 97.5)}
    if other is not None:
        P2, R2 = arrays(other); _, r2, f2 = stats(P2, R2)
        out.update(dR_lo=np.nanpercentile(r1 - r2, 2.5), dR_hi=np.nanpercentile(r1 - r2, 97.5),
                   dF1_lo=np.nanpercentile(f1 - f2, 2.5), dF1_hi=np.nanpercentile(f1 - f2, 97.5))
    return out


def cv_retune(per, op, reps=20, folds=5, seed=42):
    """5-fold x 20-repeat cross-validation over names: theta chosen on 4 folds by the operating-point rule
    (OP1: macro P >= 0.90, then highest R; OP2: highest F1), scored on the held-out fold. `per` has one row per name
    and theta."""
    names = np.array(sorted(per.name.unique()))
    rng = np.random.default_rng(seed); res = []
    for r in range(reps):
        parts = np.array_split(rng.permutation(names), folds)
        for f in range(folds):
            te = set(parts[f]); tr = per[~per.name.isin(te)]
            g = pd.DataFrame([(th, *list(aggregate(x).values())[:3]) for th, x in tr.groupby("theta")], columns=["theta", "P", "R", "F1"])
            th = pick_theta(g, op)
            a = aggregate(per[per.name.isin(te) & (per.theta == th)])
            res.append(dict(rep=r, fold=f, theta=th, **a))
    return pd.DataFrame(res)


def pick_theta(g, op):
    """g: one row per theta with macro P, R, F1."""
    if op == "OP1":
        ok = g[g.P >= 0.90]
        return (ok.sort_values(["R", "P"], ascending=False) if len(ok) else g.sort_values("P", ascending=False)).iloc[0].theta
    return g.sort_values(["F1", "P"], ascending=False).iloc[0].theta
