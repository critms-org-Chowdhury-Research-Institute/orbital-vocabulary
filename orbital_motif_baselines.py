#!/usr/bin/env python3
"""
Orbital completion: vocabulary against standard learners.

Task  For a held-out orbital the coefficients on the observed atoms S are given and the
    coefficients on the other atoms U are predicted.  Every method keeps the observed part and fills
    in U, and is scored by the real-space overlap with the true full orbital.
    Observations: metal_atoms (primary), halogen_atoms, random_atoms.

Methods (trained only on the five other metals of the same family)
    vocabulary         K = 16 medoids, all lattice copies, k = 3 entries chosen and fitted on S
    vocabulary_tuned   the same with (K, k) chosen by the nested procedure used for the baselines
    gappy_pod          Gappy proper orthogonal decomposition
    ridge              linear map S -> U, Tikhonov regularised
    krr                kernel ridge regression, Gaussian kernel
    knn                k nearest neighbours, distance weighted
    mlp                one-hidden-layer neural network (primary observation only)
    Baselines are scale-equivariant, trained with both signs of every orbital, and trained with and
    without lattice augmentation.  Hyperparameters are chosen by nested leave-one-metal-out.

Tests (fixed in advance; 95 % CI by resampling the six metals; both families must agree)
    Q1  BEATS if the mean difference is >= 0.03, CI lower bound > 0 and >= 4 of 6 metals positive;
        LOSES in the mirror case; otherwise TIE.  Each baseline in its better augmentation.
    Q2  gain of each baseline from lattice augmentation and the remaining gap to the vocabulary.
    Q3  Spearman correlation between the observed-part residual and the completion overlap;
        INFORMATIVE if rho <= -0.40 in both families.
Data efficiency: training on 1 to 5 of the other metals (metal_atoms).

Output   stage13_results.csv, stage13_data_efficiency.csv, stage13_report.txt, figures

Usage    python orbital_motif_baselines.py --selftest
         python orbital_motif_baselines.py --codes orbital_code_output --basis medium --output stage13_output
         python orbital_motif_baselines.py --codes orbital_code_output --basis medium --output stage13_output --fast
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from orbital_motif_ablation import VARIANTS, _gauge_scramble, sim_matrix
from orbital_motif_completion import masks
from orbital_motif_control import class_cache
from orbital_motif_dictionary import kmedoids, plant
from orbital_motif_library import _unit_rows, build_library, make_world, metal_boot

OBS = ("metal_atoms", "halogen_atoms", "random_atoms")
K_DICT, K_COEF = 16, 3
BASELINES = ("gappy_pod", "ridge", "krr", "knn", "mlp")
AUGS = ("none", "lattice")
M_BEAT, N_POS = 0.03, 4
RHO_INF = -0.40
PRIMARY_OBS = "metal_atoms"
HEAVY = ("mlp",)          # run on the primary observation only
N_INNER = 3
GRIDS = {
    "gappy_pod": [dict(r=r) for r in (2, 4, 8, 16, 32, 64)],
    "ridge": [dict(lam=l) for l in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)],
    "krr": [dict(ell=e, lam=l) for e in (0.5, 1.0, 2.0) for l in (1e-3, 1e-2, 1e-1)],
    "knn": [dict(k=k) for k in (1, 3, 5, 10)],
    "mlp": [dict(wd=w) for w in (1e-4, 1e-2)],
}
VOCAB_GRID = [dict(K=K, k=k) for K in (8, 16, 32, 64) for k in (1, 2, 3, 5, 8)]
LABEL = {"vocabulary": "vocabulary, K=16, k=3", "vocabulary_tuned": "vocabulary (tuned)", "gappy_pod": "Gappy POD", "ridge": "ridge", "krr": "kernel ridge",
         "knn": "k-NN", "mlp": "neural net", "floor": "observed part only"}


# ============================================================
# Data
# ============================================================

def models_for(ob, models):
    return [m for m in models if ob == PRIMARY_OBS or m not in HEAVY]


def train_matrix(L, gs, aug):
    """Unit-normalised training codes, both signs; lattice augmentation adds every lattice orientation."""
    rows = [L.orbs[g]["Xc"] if aug == "lattice" else L.orbs[g]["Xc"][:1] for g in gs]
    Z = np.concatenate(rows)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-300)
    return np.concatenate([Z, -Z])


def split_xy(Z, S, U):
    X = Z[:, S]
    ns = np.linalg.norm(X, axis=1)
    keep = ns > 1e-8
    return X[keep] / ns[keep, None], Z[keep][:, U] / ns[keep, None]


def _ov(a, b, W):
    a, b = a @ W, b @ W
    return abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)


def fill(t, U, yU):
    c = t.copy()
    c[U] = yU
    return c


# ============================================================
# Baselines: each fit_grid returns one predictor per grid point; a predictor maps a raw observed part c_S to y_U
# ============================================================

def _scaled(f):
    def p(cS):
        s = np.linalg.norm(cS)
        return f(cS / s) * s if s > 0 else np.zeros_like(f(np.zeros_like(cS)))
    return p


def fit_gappy(Z, S, U, grid):
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    out = []
    for hp in grid:
        r = min(hp["r"], Vt.shape[0])
        Phi = Vt[:r].T
        PS, PU = Phi[S], Phi[U]
        lam = 1e-8 * float(np.trace(PS.T @ PS))
        M = np.linalg.solve(PS.T @ PS + lam * np.eye(r), PS.T)

        def p(cS, M=M, PU=PU):
            return PU @ (M @ cS)
        out.append(p)
    return out


def fit_ridge(Z, S, U, grid):
    X, Y = split_xy(Z, S, U)
    G = X.T @ X
    e, Q = np.linalg.eigh(G)
    QtXtY = Q.T @ (X.T @ Y)
    sc = float(np.trace(G)) / G.shape[0]
    out = []
    for hp in grid:
        B = Q @ (QtXtY / (e + hp["lam"] * sc)[:, None])
        out.append(_scaled(lambda x, B=B: x @ B))
    return out


def _sqd(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def fit_krr(Z, S, U, grid):
    X, Y = split_xy(Z, S, U)
    D2 = _sqd(X, X)
    med = float(np.sqrt(np.median(D2[np.triu_indices(len(X), 1)]))) if len(X) > 1 else 1.0
    out, cache = [], {}
    for hp in grid:
        ell = hp["ell"] * max(med, 1e-6)
        if ell not in cache:
            w, V = np.linalg.eigh(np.exp(-D2 / (2 * ell * ell)))
            cache[ell] = (w, V, V.T @ Y)
        w, V, VtY = cache[ell]
        alpha = V @ (VtY / (np.maximum(w, 0) + hp["lam"])[:, None])
        out.append(_scaled(lambda x, a=alpha, l=ell: np.exp(-_sqd(x[None], X)[0] / (2 * l * l)) @ a))
    return out


def fit_knn(Z, S, U, grid):
    X, Y = split_xy(Z, S, U)
    out = []
    for hp in grid:
        k = min(hp["k"], len(X))

        def f(x, k=k):
            d = np.sqrt(np.maximum(2.0 - 2.0 * (X @ x), 0.0))
            nn = np.argpartition(d, k - 1)[:k]
            w = 1.0 / (d[nn] + 1e-6)
            return (w[:, None] * Y[nn]).sum(0) / w.sum()
        out.append(_scaled(f))
    return out


def _mlp_train(X, Y, wd, H=64, epochs=600, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = Y.shape[1]
    ys = float(Y.std()) + 1e-12
    Yn = Y / ys
    P = [rng.normal(0, 1 / np.sqrt(d), (d, H)), np.zeros(H), rng.normal(0, 1 / np.sqrt(H), (H, m)), np.zeros(m)]
    M1 = [np.zeros_like(p) for p in P]
    M2 = [np.zeros_like(p) for p in P]
    b1, b2 = 0.9, 0.999
    for t in range(1, epochs + 1):
        A = np.tanh(X @ P[0] + P[1])
        E = (A @ P[2] + P[3] - Yn) / n
        dA = (E @ P[2].T) * (1 - A * A)
        gr = [X.T @ dA + wd * P[0], dA.sum(0), A.T @ E + wd * P[2], E.sum(0)]
        for i in range(4):
            M1[i] = b1 * M1[i] + (1 - b1) * gr[i]
            M2[i] = b2 * M2[i] + (1 - b2) * gr[i] ** 2
            P[i] -= lr * (M1[i] / (1 - b1 ** t)) / (np.sqrt(M2[i] / (1 - b2 ** t)) + 1e-8)
    return lambda x: (np.tanh(x @ P[0] + P[1]) @ P[2] + P[3]) * ys


def fit_mlp(Z, S, U, grid):
    X, Y = split_xy(Z, S, U)
    return [_scaled(_mlp_train(X, Y, hp["wd"])) for hp in grid]


FITTERS = {"gappy_pod": fit_gappy, "ridge": fit_ridge, "krr": fit_krr, "knn": fit_knn, "mlp": fit_mlp}


# ============================================================
# Vocabulary completion, keeping the observed part
# ============================================================

def vocab_complete(L, fam, atoms, targets, S, U, ks=(K_COEF,)):
    """Greedy selection on the observed coordinates; after each step the selected entries are refitted on S.
    Returns, per target, {k: (fill vector with the observed part kept, full reconstruction, observed residual)}."""
    cp = np.stack([T @ a for a in atoms for T in L.Tm[fam]])
    Us = _unit_rows(cp[:, S])
    kmax = min(max(ks), len(cp))
    out = []
    for g in targets:
        t = L.orbs[g]["Xc"][0]
        ts = t[S]
        nts = np.linalg.norm(ts)
        u = ts / nts
        r, sel, res = u.copy(), [], {}
        for step in range(1, kmax + 1):
            c = np.abs(Us @ r)
            if sel:
                c[sel] = -1.0
            sel.append(int(np.argmax(c)))
            coef, *_ = np.linalg.lstsq(cp[sel][:, S].T, ts, rcond=None)
            r = u - (cp[sel][:, S].T @ coef) / nts
            if step in ks or step == kmax:
                rec = cp[sel].T @ coef
                res[step] = (fill(t, U, rec[U]), rec, float(np.linalg.norm(ts - rec[S]) / nts))
        out.append({k: res[min(k, kmax)] for k in ks})
    return out


def medoid_atoms(L, fam, M, train, K=K_DICT):
    pos = {g: n for n, g in enumerate(L.fams[fam])}
    ptr = [pos[g] for g in train]
    return np.stack([L.orbs[train[m]]["Xc"][0] for m in kmedoids(M[np.ix_(ptr, ptr)], K)])


def choose_vocab(L, fam, M, train, S, U, rng):
    """Nested leave-one-metal-out choice of (K, k) for the vocabulary, exactly as for the baselines."""
    tms = sorted({L.orbs[g]["tm"] for g in train})
    inner = list(rng.permutation(tms))[:min(N_INNER, len(tms) - 1)]
    ks = tuple(sorted({h["k"] for h in VOCAB_GRID}))
    acc = {}
    for v in inner:
        itr = [g for g in train if L.orbs[g]["tm"] != v]
        ival = [g for g in train if L.orbs[g]["tm"] == v]
        for K in sorted({h["K"] for h in VOCAB_GRID}):
            res = vocab_complete(L, fam, medoid_atoms(L, fam, M, itr, K), ival, S, U, ks)
            for k in ks:
                sc = np.mean([_ov(r[k][0], L.orbs[g]["Xc"][0], L.Wh[L.orbs[g]["system"]]) for g, r in zip(ival, res)])
                acc[(K, k)] = acc.get((K, k), 0.0) + sc
    K, k = max(acc, key=acc.get)
    return dict(K=K, k=k)


# ============================================================
# Nested hyperparameter choice and scoring
# ============================================================

def score(L, targets, preds, S, U):
    out = []
    for g, p in zip(targets, preds):
        t = L.orbs[g]["Xc"][0]
        out.append(_ov(fill(t, U, p(t[S])), t, L.Wh[L.orbs[g]["system"]]))
    return np.array(out)


def choose_hp(L, fam, model, aug, train, S, U, rng):
    tms = sorted({L.orbs[g]["tm"] for g in train})
    inner = list(rng.permutation(tms))[:min(N_INNER, len(tms) - 1)]
    grid = GRIDS[model]
    acc = np.zeros(len(grid))
    for v in inner:
        itr = [g for g in train if L.orbs[g]["tm"] != v]
        ival = [g for g in train if L.orbs[g]["tm"] == v]
        preds = FITTERS[model](train_matrix(L, itr, aug), S, U, grid)
        for j, p in enumerate(preds):
            acc[j] += score(L, ival, [p] * len(ival), S, U).mean()
    return int(np.argmax(acc))


def analyse(L, models, n_boot, rng, curve=True, curve_draws=3, verbose=False):
    class_cache(L)
    rows, crows, hpsel = [], [], {}
    real_x = [o["Xc"] for o in L.orbs]
    for fam, idx in L.fams.items():
        M = sim_matrix(L, fam, real_x, VARIANTS["full"])
        mk = masks(L, fam)
        nall = len(L.orbs[idx[0]]["Xc"][0])
        for tm in sorted({L.orbs[g]["tm"] for g in idx}):
            t0 = time.time()
            train = [g for g in idx if L.orbs[g]["tm"] != tm]
            targets = [g for g in idx if L.orbs[g]["tm"] == tm]
            atoms = medoid_atoms(L, fam, M, train)
            for ob in OBS:
                S = mk[ob]
                U = np.setdiff1d(np.arange(nall), S)
                voc = vocab_complete(L, fam, atoms, targets, S, U)
                hv = choose_vocab(L, fam, M, train, S, U, rng)
                hpsel[(fam, tm, ob, "vocabulary_tuned")] = hv
                at_t = medoid_atoms(L, fam, M, train, hv["K"])
                vt = vocab_complete(L, fam, at_t, targets, S, U, (hv["k"],))
                for g, r0, r1 in zip(targets, voc, vt):
                    o, t = L.orbs[g], L.orbs[g]["Xc"][0]
                    W = L.Wh[o["system"]]
                    base = dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], obs=ob)
                    for name, (fv, rv, res), hp in (("vocabulary", r0[K_COEF], f"K={K_DICT}, k={K_COEF}"),
                                                    ("vocabulary_tuned", r1[hv["k"]], f"K={len(at_t)}, k={hv['k']}")):
                        rows.append({**base, "model": name, "aug": "built-in", "overlap": _ov(fv, t, W),
                                     "replace_overlap": _ov(rv, t, W), "residual": res, "hp": hp})
                    rows.append({**base, "model": "floor", "aug": "-", "overlap": _ov(fill(t, U, np.zeros(len(U))), t, W)})
                for model in models_for(ob, models):
                    for aug in AUGS:
                        j = choose_hp(L, fam, model, aug, train, S, U, rng)
                        hpsel[(fam, tm, ob, model, aug)] = j
                        p = FITTERS[model](train_matrix(L, train, aug), S, U, [GRIDS[model][j]])[0]
                        sc = score(L, targets, [p] * len(targets), S, U)
                        for g, s in zip(targets, sc):
                            o = L.orbs[g]
                            rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], obs=ob,
                                             model=model, aug=aug, overlap=float(s), hp=str(GRIDS[model][j])))
            if curve:
                S = mk["metal_atoms"]
                U = np.setdiff1d(np.arange(nall), S)
                tms = sorted({L.orbs[g]["tm"] for g in train})
                for m in range(1, len(tms) + 1):
                    draws = [tms] if m == len(tms) else [list(rng.choice(tms, m, replace=False)) for _ in range(curve_draws)]
                    for d, sub in enumerate(draws):
                        tr = [g for g in train if L.orbs[g]["tm"] in sub]
                        hv = hpsel[(fam, tm, "metal_atoms", "vocabulary_tuned")]
                        voc = vocab_complete(L, fam, medoid_atoms(L, fam, M, tr, hv["K"]), targets, S, U, (hv["k"],))
                        vs = [_ov(r[hv["k"]][0], L.orbs[g]["Xc"][0], L.Wh[L.orbs[g]["system"]]) for g, r in zip(targets, voc)]
                        crows.append(dict(family=fam, tm=tm, n_metals=m, draw=d, model="vocabulary_tuned",
                                          overlap=float(np.mean(vs))))
                        Z = train_matrix(L, tr, "lattice")
                        for model in [x for x in models if x != "mlp"]:
                            j = hpsel[(fam, tm, "metal_atoms", model, "lattice")]
                            p = FITTERS[model](Z, S, U, [GRIDS[model][j]])[0]
                            crows.append(dict(family=fam, tm=tm, n_metals=m, draw=d, model=model,
                                              overlap=float(score(L, targets, [p] * len(targets), S, U).mean())))
            if verbose:
                print(f"  {fam} held-out {tm}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    return dict(df=df, curve=pd.DataFrame(crows), tests=tests(df, models, rng, n_boot))


# ============================================================
# Tests
# ============================================================

def _cmp(a, b, rng, n_boot):
    """a, b: frames with columns family, tm, system, key, overlap.  Verdict per family and overall."""
    w = a.merge(b, on=["family", "tm", "system", "key"], suffixes=("_a", "_b"))
    w["diff"] = w.overlap_a - w.overlap_b
    out = []
    for fam, g in w.groupby("family"):
        m, lo, hi, npos, nm = metal_boot(g, "diff", rng, n_boot)
        nneg = int((g.groupby("tm")["diff"].mean() < 0).sum())
        if m >= M_BEAT and lo > 0 and npos >= N_POS:
            v = "BEATS"
        elif m <= -M_BEAT and hi < 0 and nneg >= N_POS:
            v = "LOSES"
        else:
            v = "TIE"
        out.append(dict(family=fam, a=g.overlap_a.mean(), b=g.overlap_b.mean(), diff=m, ci_lo=lo, ci_hi=hi,
                        metals_positive=npos, n_metals=nm, verdict=v))
    r = pd.DataFrame(out)
    vs = set(r.verdict)
    return r, ("BEATS" if vs == {"BEATS"} else "LOSES" if vs == {"LOSES"} else "TIE")


def _sel(df, ob, model, aug=None):
    d = df[(df.obs == ob) & (df.model == model)]
    if aug is not None:
        d = d[d.aug == aug]
    return d[["family", "tm", "system", "key", "overlap"]]


def tests(df, models, rng, n_boot):
    T = {"q1": {}, "q2": {}, "q1_overall": {}}
    for ob in OBS:
        voc = _sel(df, ob, "vocabulary_tuned")
        res = {}
        for model in models_for(ob, models):
            best = []
            for fam in sorted(df.family.unique()):
                m = {a: _sel(df, ob, model, a).query("family == @fam").overlap.mean() for a in AUGS}
                best.append(_sel(df, ob, model, max(m, key=m.get)).query("family == @fam"))
            res[model] = _cmp(voc, pd.concat(best), rng, n_boot)
            T["q2"][(ob, model)] = _cmp(voc, _sel(df, ob, model, "lattice"), rng, n_boot)
        T["q1"][ob] = res
        vs = [v for _, v in res.values()]
        T["q1_overall"][ob] = ("OUTPERFORMS" if all(v == "BEATS" for v in vs) else
                               "UNDERPERFORMS" if any(v == "LOSES" for v in vs) else "COMPETITIVE")
    v = df[df.model == "vocabulary_tuned"]
    rel = {}
    for (ob, fam), g in v.groupby(["obs", "family"]):
        rel[(ob, fam)] = float(pd.Series(g.residual.to_numpy()).rank().corr(pd.Series(g.overlap.to_numpy()).rank()))
    T["q3"] = rel
    p = [rel[("metal_atoms", f)] for f in sorted(df.family.unique())]
    T["q3_verdict"] = "INFORMATIVE" if all(x <= RHO_INF for x in p) else "WEAK"
    return T


# ============================================================
# Report and figures
# ============================================================

def report(A, L, models):
    df, T, cv = A["df"], A["tests"], A["curve"]
    out = []
    P = out.append
    fams = sorted(df.family.unique())
    P("=" * 104)
    P("BASELINES REPORT  --  vocabulary completion versus standard learners (leave-one-metal-out, nested hyperparameter choice)")
    P("=" * 104)
    P(f"systems {len({o['system'] for o in L.orbs})}   vocabulary: K = {K_DICT} medoids, k = {K_COEF}   baselines: {', '.join(models)}")
    P("Every method keeps the observed part and fills in the rest; score = real-space overlap with the true full orbital.")
    P("")
    P("MEAN OVERLAP WITH THE TRUE ORBITAL   (baselines: no augmentation / lattice augmentation)")
    for ob in OBS:
        P(f"  {ob}")
        for fam in fams:
            d = df[(df.obs == ob) & (df.family == fam)]
            f = lambda mo, au=None: d[(d.model == mo) & ((d.aug == au) if au else True)].overlap.mean()
            line = (f"    {fam:<7} vocabulary tuned {f('vocabulary_tuned'):.3f} (K=16,k=3: {f('vocabulary'):.3f})   "
                    f"floor {f('floor'):.3f}   ")
            line += "   ".join(f"{mo} {f(mo, 'none'):.3f}/{f(mo, 'lattice'):.3f}" for mo in models_for(ob, models))
            P(line)
    P("")
    hv = df[(df.model == "vocabulary_tuned") & (df.obs == PRIMARY_OBS)].groupby(["family", "tm"]).hp.first()
    P("Vocabulary (K, k) chosen by nested leave-one-metal-out, metal_atoms: " + "; ".join(f"{f} {t}: {h}" for (f, t), h in hv.items()))
    P("")
    P(f"Q1  PRIMARY (metal_atoms): tuned vocabulary versus each baseline in its better augmentation   BEATS needs diff >= {M_BEAT:.2f}, "
      f"CI lower > 0, >= {N_POS}/6 metals, both families")
    for ob in OBS:
        tag = "PRIMARY" if ob == "metal_atoms" else "secondary"
        P(f"  {ob} ({tag}): {T['q1_overall'][ob]}")
        for model, (r, v) in T["q1"][ob].items():
            for _, x in r.iterrows():
                P(f"      vs {model:<10}{x.family:<8} {x.a:.3f} vs {x.b:.3f}  diff {x['diff']:+.3f}  [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}]"
                  f"  metals+ {x.metals_positive}/{x.n_metals}  {x.verdict}")
            P(f"      -> {model}: {v}")
    P("")
    P("Q2  SYMMETRY: built in (vocabulary) or learned from lattice augmentation (baselines)?   metal_atoms")
    P(f"  {'baseline':<11}{'family':<8}{'none':>7}{'lattice':>9}{'gain':>8}{'gap to vocabulary':>20}   verdict vs lattice-augmented")
    for model in models:
        r, v = T["q2"][("metal_atoms", model)]
        for _, x in r.iterrows():
            d = df[(df.obs == "metal_atoms") & (df.family == x.family) & (df.model == model)]
            n0, n1 = d[d.aug == "none"].overlap.mean(), d[d.aug == "lattice"].overlap.mean()
            P(f"  {model:<11}{x.family:<8}{n0:7.3f}{n1:9.3f}{n1 - n0:+8.3f}{x['diff']:+20.3f}   {x.verdict}")
    P("")
    P(f"Q3  RELIABILITY: Spearman rho between the observed-part residual and the completion overlap (INFORMATIVE if <= {RHO_INF})")
    for ob in OBS:
        P("  " + f"{ob:<15}" + "   ".join(f"{fam} {T['q3'][(ob, fam)]:+.2f}" for fam in fams))
    v = df[(df.model == "vocabulary_tuned") & (df.obs == "metal_atoms")]
    for fam in fams:
        g = v[v.family == fam]
        lo = g.residual <= g.residual.median()
        P(f"  {fam}: completion of the half with the smaller residual {g[lo].overlap.mean():.3f}, other half {g[~lo].overlap.mean():.3f}")
    P(f"  verdict (metal_atoms): {T['q3_verdict']}")
    if len(cv):
        P("")
        P("DATA EFFICIENCY  metal_atoms, mean overlap against the number of training metals (baselines with lattice augmentation)")
        for fam in fams:
            P(f"  {fam}")
            c = cv[cv.family == fam].groupby(["model", "n_metals"]).overlap.mean().unstack("n_metals")
            P("    " + f"{'model':<12}" + "".join(f"{int(n):>8}" for n in c.columns))
            for mo in ["vocabulary_tuned"] + [x for x in models if x != "mlp"]:
                if mo in c.index:
                    P("    " + f"{mo:<12}" + "".join(f"{c.loc[mo, n]:8.3f}" for n in c.columns))
    P("")
    P("HOW TO READ THIS")
    P("  * All methods see exactly the same training orbitals and the same observed part; none sees the held-out metal.")
    P("  * Q1 asks whether the vocabulary is better than standard learners at the same task.")
    P("  * Q2 asks whether symmetry must be built in: if augmentation closes the gap, it can also be learned from data.")
    P("  * Q3 asks whether the method knows when it fails, from information available without the answer.")
    P("  * 36 systems from 6 metals; intervals resample whole metals; the observed part is the true DFT coefficient.")
    return "\n".join(out)


def figures(A, models, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, cv = A["df"], A["curve"]
    fams = sorted(df.family.unique())
    fig, axes = plt.subplots(1, len(fams), figsize=(5.5 * len(fams), 3.8), squeeze=False, sharey=True)
    for ax, fam in zip(axes[0], fams):
        d = df[(df.obs == "metal_atoms") & (df.family == fam)]
        names = ["vocabulary_tuned", "vocabulary"] + list(models) + ["floor"]
        for i, mo in enumerate(names):
            if mo in ("vocabulary_tuned", "vocabulary", "floor"):
                ax.plot(i, d[d.model == mo].overlap.mean(), "D" if mo == "floor" else "o",
                        color="#6B6B6B" if mo == "floor" else "#1F5FA8", ms=7)
            else:
                for au, mk, c in (("none", "s", "#C4622D"), ("lattice", "^", "#2A8C6E")):
                    ax.plot(i, d[(d.model == mo) & (d.aug == au)].overlap.mean(), mk, color=c, ms=6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([LABEL[n] for n in names], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{fam}: metal atoms observed")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("overlap with the true orbital")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage13_baselines.png", dpi=200)
    plt.close(fig)
    if len(cv):
        fig, axes = plt.subplots(1, len(fams), figsize=(5.5 * len(fams), 3.6), squeeze=False, sharey=True)
        for ax, fam in zip(axes[0], fams):
            c = cv[cv.family == fam].groupby(["model", "n_metals"]).overlap.mean().unstack("n_metals")
            for mo in c.index:
                ax.plot(c.columns, c.loc[mo], marker="o", lw=2.2 if mo.startswith("vocabulary") else 1.2, label=LABEL.get(mo, mo))
            ax.set_xlabel("number of training metals")
            ax.set_title(fam)
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel("overlap with the true orbital")
        axes[0][0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "stage13_data_efficiency.png", dpi=200)
        plt.close(fig)
    v = df[(df.model == "vocabulary_tuned") & (df.obs == "metal_atoms")]
    fig, axes = plt.subplots(1, len(fams), figsize=(5.0 * len(fams), 3.6), squeeze=False, sharey=True)
    for ax, fam in zip(axes[0], fams):
        g = v[v.family == fam]
        ax.scatter(g.residual, g.overlap, s=12, color="#1F5FA8")
        ax.set_xlabel("residual on the observed part")
        ax.set_title(fam)
    axes[0][0].set_ylabel("completion overlap")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage13_reliability.png", dpi=200)
    plt.close(fig)


def run(code_dir, basis, out_dir, fast=False, n_boot=2000, sym_tol=0.30, n_points=40000, seed=0, make_figs=True):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in BASELINES if not (fast and m == "mlp")]
    L = build_library(code_dir, basis, sym_tol=sym_tol, n_points=n_points, seed=seed)
    A = analyse(L, models, n_boot, np.random.default_rng(seed), curve=not fast, verbose=True)
    A["df"].to_csv(out / "stage13_results.csv", index=False)
    if len(A["curve"]):
        A["curve"].to_csv(out / "stage13_data_efficiency.csv", index=False)
    txt = report(A, L, models)
    (out / "stage13_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if make_figs:
        figures(A, models, out)
    print(f"({time.time() - t0:.0f} s)  files written to {out}")
    return A


# ============================================================
# Self-test
# ============================================================

def selftest(full=False):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and bool(cond)

    print("SELF-TEST on planted synthetic worlds (mechanism checks only)")
    tmp = Path(tempfile.mkdtemp(prefix="baselines_selftest_"))
    base = tmp / "base"
    base.mkdir()
    make_world(base, "shared", 1)
    mot, rg = {}, np.random.default_rng(7)
    models = list(BASELINES) if full else ["gappy_pod", "ridge", "knn"]

    def rnd(o):
        k = (o["system"], o["key"])
        if k not in mot:
            mot[k] = int(rg.integers(3))
        return mot[k]

    def fresh(seed):
        L = build_library(base, "medium", n_points=6000, seed=seed, verbose=False)
        class_cache(L)
        return L

    def mean(A, ob, model, aug=None):
        d = A["df"]
        d = d[(d.obs == ob) & (d.model == model)]
        return d[d.aug == aug].overlap.mean() if aug else d.overlap.mean()

    print("\n[1] leakage: nothing outside the observed coordinates may reach any prediction")
    L = fresh(5)
    plant(L, rnd, 5, 0.1)
    fam = next(iter(L.fams))
    idx = L.fams[fam]
    train = [g for g in idx if L.orbs[g]["tm"] != "Fe"]
    tgt = [g for g in idx if L.orbs[g]["tm"] == "Fe"][:3]
    S = masks(L, fam)["metal_atoms"]
    U = np.setdiff1d(np.arange(len(L.orbs[idx[0]]["Xc"][0])), S)
    atoms = np.stack([L.orbs[g]["Xc"][0] for g in train[:16]])
    preds = {m: FITTERS[m](train_matrix(L, train, "lattice"), S, U, [GRIDS[m][1]])[0] for m in models}
    before = {m: [preds[m](L.orbs[g]["Xc"][0][S]) for g in tgt] for m in models}
    v1 = vocab_complete(L, fam, atoms, tgt, S, U)
    rr = np.random.default_rng(1)
    for g in tgt:
        x = L.orbs[g]["Xc"].copy()
        x[:, U] = rr.normal(size=(x.shape[0], len(U)))
        L.orbs[g]["Xc"] = x
    after = {m: [preds[m](L.orbs[g]["Xc"][0][S]) for g in tgt] for m in models}
    v2 = vocab_complete(L, fam, atoms, tgt, S, U)
    same = all(np.allclose(a, b) for m in models for a, b in zip(before[m], after[m]))
    same = same and all(np.allclose(a[K_COEF][1], b[K_COEF][1]) for a, b in zip(v1, v2))
    check(same, "predictions identical when the unobserved part of the targets is replaced by noise")

    print("\n[2] consistent low-rank world (three shared shapes per class, stored orientation consistent)")
    L = fresh(2)
    plant(L, rnd, 2, 0.05)
    t0 = time.time()
    A = analyse(L, models, 300, np.random.default_rng(2), curve=False)
    ob = "metal_atoms"
    msg = "  ".join(f"{m} {mean(A, ob, m, 'none'):.2f}/{mean(A, ob, m, 'lattice'):.2f}" for m in models)
    print(f"   vocabulary {mean(A, ob, 'vocabulary'):.2f} tuned {mean(A, ob, 'vocabulary_tuned'):.2f}  floor {mean(A, ob, 'floor'):.2f}  {msg}   ({time.time() - t0:.0f} s)")
    check(mean(A, ob, "vocabulary") > mean(A, ob, "floor") + 0.10, "vocabulary fills in the rest")
    check(mean(A, ob, "vocabulary_tuned") >= mean(A, ob, "vocabulary") - 0.02, "tuning (K, k) does not make the vocabulary worse")
    check(mean(A, ob, "gappy_pod", "none") > mean(A, ob, "floor") + 0.10, "Gappy POD works when shapes are shared")
    check(mean(A, ob, "ridge", "none") > mean(A, ob, "floor") + 0.10, "ridge works when shapes are shared")
    rho = A["tests"]["q3"][(ob, fam)]
    print(f"   reliability rho {rho:+.2f}")

    print("\n[3] the same world with every orbital stored in a random lattice orientation (gauge scrambled)")
    L = fresh(3)
    plant(L, rnd, 3, 0.05)
    _gauge_scramble(L, np.random.default_rng(3))
    t0 = time.time()
    A = analyse(L, models, 300, np.random.default_rng(3), curve=False)
    msg = "  ".join(f"{m} {mean(A, ob, m, 'none'):.2f}/{mean(A, ob, m, 'lattice'):.2f}" for m in models)
    print(f"   vocabulary {mean(A, ob, 'vocabulary'):.2f} tuned {mean(A, ob, 'vocabulary_tuned'):.2f}  floor {mean(A, ob, 'floor'):.2f}  {msg}   ({time.time() - t0:.0f} s)")
    check(mean(A, ob, "vocabulary") > mean(A, ob, "floor") + 0.10, "vocabulary is unaffected by the stored orientation")
    check(mean(A, ob, "gappy_pod", "lattice") > mean(A, ob, "gappy_pod", "none") + 0.03,
          "lattice augmentation helps a baseline when orientations are scrambled")

    print("\n[4] independent orbitals everywhere (nothing to learn: no method may beat the floor)")
    L = fresh(4)
    n = {"i": 0}

    def uniq(o):
        n["i"] += 1
        return n["i"]
    plant(L, uniq, 4, 0.0)
    A = analyse(L, models, 300, np.random.default_rng(4), curve=False)
    fl = mean(A, ob, "floor")
    best = max([mean(A, ob, "vocabulary"), mean(A, ob, "vocabulary_tuned")] + [mean(A, ob, m, a) for m in models for a in AUGS])
    print(f"   floor {fl:.2f}  best method {best:.2f}")
    check(best < fl + 0.05, "no method gains more than 0.05 over the floor")

    print("\n[5] reliability: half the orbitals shared, half independent (the residual must tell them apart)")
    L = fresh(6)
    n2 = {"i": 1000}

    def half(o):
        if o["key"] in ("ha", "la"):
            return rnd(o)
        n2["i"] += 1
        return n2["i"]
    plant(L, half, 6, 0.05)
    A = analyse(L, ["ridge"], 300, np.random.default_rng(6), curve=False)
    rhos = [A["tests"]["q3"][(ob, f)] for f in L.fams]
    print("   rho " + "  ".join(f"{r:+.2f}" for r in rhos))
    check(all(r <= RHO_INF for r in rhos), "residual on the observed part predicts the completion quality")

    print("\n[6] data-efficiency curve runs and the vocabulary improves with more training metals")
    L = fresh(7)
    plant(L, rnd, 7, 0.05)
    A = analyse(L, ["ridge"], 200, np.random.default_rng(7), curve=True, curve_draws=1)
    c = A["curve"][A["curve"].model == "vocabulary_tuned"].groupby("n_metals").overlap.mean()
    print("   vocabulary by n_metals: " + "  ".join(f"{int(k)}: {v:.2f}" for k, v in c.items()))
    check(c.iloc[-1] >= c.iloc[0] - 0.02, "more training metals do not make the vocabulary worse")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage13_output")
    ap.add_argument("--fast", action="store_true", help="skip the neural net and the data-efficiency curve")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-full", action="store_true", help="self-test with all five baselines (slower)")
    a = ap.parse_args()
    if a.selftest or a.selftest_full:
        sys.exit(selftest(full=a.selftest_full))
    run(a.codes, a.basis, a.output, a.fast, a.n_boot, a.sym_tol, a.n_points, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
