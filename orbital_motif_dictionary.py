#!/usr/bin/env python3
"""
A small vocabulary of orbitals learned on five metals and tested on the sixth.

Method
    * An entry is a code vector in one symmetry class, used with all its lattice-symmetry copies.
    * Similarity between orbitals is gauge-free: |cosine| in the real-space metric A of the system,
      maximised over the lattice operations and the overall sign.
    * k-medoids on that similarity gives K entries that are real orbitals.  An optional refinement
      replaces each entry by the vector that maximises the summed squared overlap with its aligned
      members (a generalised eigenproblem), projected back into its symmetry class.
    * An orbital is expressed by orthogonal matching pursuit over the entries and their copies in the
      target system's metric (k entries combined).

Tests (fixed in advance; leave-one-metal-out)
    G1  the vocabulary learned from the real orbitals beats the same procedure run on weight-matched
        (R2) and sign-scrambled (S) copies: K = 16, k = 3, difference >= 0.10, CI lower bound > 0,
        >= 5 of 6 metals positive, in both families.
    G2  refined entries against medoid entries, judged with one entry (k = 1).
    Descriptive: overlap against K (4, 8, 16, 32), against the full library and a random subset.
    C   whether the best entry can be chosen from composition alone (key, halogen, metal group).

Output   stage10_results.csv, stage10_composition.csv, stage10_overlap_by_K.csv, stage10_report.txt, figures

Usage    python orbital_motif_dictionary.py --selftest
         python orbital_motif_dictionary.py --codes orbital_code_output --basis medium --output stage10_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve as lin_solve

from orbital_motif_control import class_cache, class_projector, make_twins, twin_S
from orbital_motif_library import (METAL_COL, _unit_rows, build_library, make_world, metal_boot, omp, overall,
                                   overlap_matrix)

DICT_KS = (4, 8, 16, 32)
PRIMARY_K, PRIMARY_KS = 16, 3
KS_SPARSE = (1, 2, 3, 5)
CTRL = ("S", "R2")
M_CTRL, N_POS_CTRL = 0.10, 5          # G1
M_LEARN, N_POS_LEARN = 0.03, 4        # G2
M_COMP, N_POS_COMP = 0.05, 4          # C
M_PARTIAL = 0.03
RIDGE = 0.1                          # shrinks refined entries toward the average code
G2_KS = 1                            # refinement is judged with one entry
N_RANDSUB = 3
GROUP = {"Fe": 8, "Ru": 8, "Os": 8, "Co": 9, "Rh": 9, "Ir": 9}
PERIOD = {"Fe": 3, "Co": 3, "Ru": 4, "Rh": 4, "Os": 5, "Ir": 5}
SUPP = "SUPPORTED"


# ============================================================
# Gauge-free overlaps between atoms and orbitals
# ============================================================

def atom_sims(L, fam, atoms, xcs, idx):
    """sims (K, n) and best lattice copy (K, n): |cos| in each orbital's own metric, maximised over the lattice copies of
    the orbital (equivalent to maximising over the atom's copies) and the sign."""
    nops, n, K = L.nops[fam], len(idx), len(atoms)
    sims, best = np.zeros((K, n)), np.zeros((K, n), dtype=int)
    sysn = np.array([L.orbs[g]["system"] for g in idx])
    for s in dict.fromkeys(sysn):
        cols = np.where(sysn == s)[0]
        W = L.Wh[s]
        Aw = _unit_rows(atoms @ W)
        V = _unit_rows(np.concatenate([xcs[idx[j]] for j in cols]) @ W)
        sm = np.abs(Aw @ V.T).reshape(K, len(cols), nops)
        sims[:, cols] = sm.max(-1)
        best[:, cols] = sm.argmax(-1)
    return sims, best


def kmedoids(M, K, n_iter=25):
    """Deterministic k-medoids on similarity matrix M (n, n): farthest-point start, then assign / re-centre."""
    n = len(M)
    K = min(K, n)
    med = [int(np.argmax(M.sum(1)))]
    while len(med) < K:
        far = np.max(M[:, med], axis=1)
        far[med] = 9.0
        med.append(int(np.argmin(far)))
    med = np.array(med)
    for _ in range(n_iter):
        asg = np.argmax(M[:, med], axis=1)
        new = med.copy()
        for k in range(K):
            mem = np.where(asg == k)[0]
            if len(mem) > 0:
                new[k] = mem[np.argmax(M[np.ix_(mem, mem)].sum(1))]
        if np.array_equal(new, med):
            break
        med = new
    return med


def _update_atom(L, xcs, train, members, copies, P):
    """Vector a maximising sum_i (a' A_i x_i)^2 / (a' Abar a) over the aligned members x_i (unit in their own metric):
    low-rank generalised eigenproblem, closed form."""
    cols, Abar = [], 0.0
    for i in members:
        g = train[i]
        A = L.A[L.orbs[g]["system"]]
        A = (A + A.T) / 2
        x = xcs[g][copies[i]]
        cols.append(A @ x / np.sqrt(max(float(x @ A @ x), 1e-300)))
        Abar = Abar + A
    V = np.stack(cols, 1)
    Abar = Abar / len(members)
    D = len(Abar)
    B = Abar + RIDGE * np.trace(Abar) / D * np.eye(D)
    BV = lin_solve(B, V, assume_a="pos")
    G = V.T @ BV
    w, U = np.linalg.eigh((G + G.T) / 2)
    a = P @ (BV @ U[:, -1])
    nrm = np.linalg.norm(a)
    return a / nrm if nrm > 1e-12 else None


def learn_dictionary(L, fam, xcs, train, Msub, K, n_iter=8):
    """Returns (learned atoms, medoid atoms) for the training orbitals `train` (global indices); Msub = their gauge-free
    similarity matrix.  xcs: list aligned with L.orbs (real orbitals, or the twins of a control)."""
    K = min(K, len(train))
    med = kmedoids(Msub, K)
    atoms = _unit_rows(np.stack([xcs[train[m]][0] for m in med]))
    atoms_med = atoms.copy()
    cks = [L.orbs[train[m]]["ck"] for m in med]
    proj = {ck: class_projector(L, ck) for ck in set(cks)}
    best_obj, best_atoms = -1.0, atoms.copy()
    for it in range(n_iter):
        sims, copies = atom_sims(L, fam, atoms, xcs, train)
        asg = sims.argmax(0)
        obj = float(sims[asg, np.arange(len(train))].sum())
        if obj > best_obj + 1e-9:
            best_obj, best_atoms = obj, atoms.copy()
        elif it > 0:
            break
        new = atoms.copy()
        for k in range(K):
            mem = np.where(asg == k)[0]
            if len(mem) >= 2:
                a = _update_atom(L, xcs, train, mem, copies[k], proj[cks[k]])
                if a is not None:
                    new[k] = a
        atoms = new
    return best_atoms, atoms_med


def code_overlaps(L, fam, atoms, targets, xreal, kmax):
    """Sparse code (OMP, atoms and their lattice copies) in each target system's own metric -> (n_targets, kmax)."""
    Tm = L.Tm[fam]
    cp = np.stack([T @ a for a in atoms for T in Tm])
    out = []
    for g in targets:
        W = L.Wh[L.orbs[g]["system"]]
        t = xreal[g][0] @ W
        t = t / np.linalg.norm(t)
        out.append(omp(t, _unit_rows(cp @ W), kmax))
    return np.array(out)


# ============================================================
# Leave-one-metal-out: dictionaries, controls, composition
# ============================================================

def analyse(L, n_control, ks_dict, n_boot, rng, kmax=5, verbose=False):
    class_cache(L)
    real_x = [o["Xc"] for o in L.orbs]
    rows, store = [], {}
    for fam, idx in L.fams.items():
        pos = {g: n for n, g in enumerate(idx)}
        M_real = overlap_matrix(L, fam, real_x)
        ctl_x, ctl_M = {}, {}
        for ct in CTRL:
            ctl_x[ct] = [make_twins(L, real_x, ct, rng) for _ in range(n_control)]
            ctl_M[ct] = [overlap_matrix(L, fam, tw) for tw in ctl_x[ct]]
        metals = sorted({L.orbs[g]["tm"] for g in idx})
        for tm in metals:
            t0 = time.time()
            train = [g for g in idx if L.orbs[g]["tm"] != tm]
            targets = [g for g in idx if L.orbs[g]["tm"] == tm]
            ptr = [pos[g] for g in train]
            sub = lambda M: M[np.ix_(ptr, ptr)]
            res = {}                                        # (type, K) -> (n_targets, kmax)
            res[("full_library", len(train))] = code_overlaps(L, fam, np.stack([real_x[g][0] for g in train]), targets,
                                                              real_x, kmax)
            for K in ks_dict:
                a_l, a_m = learn_dictionary(L, fam, real_x, train, sub(M_real), K)
                res[("learned", K)] = code_overlaps(L, fam, a_l, targets, real_x, kmax)
                res[("medoid", K)] = code_overlaps(L, fam, a_m, targets, real_x, kmax)
                rs = [code_overlaps(L, fam, np.stack([real_x[train[j]][0] for j in rng.choice(len(train), min(K, len(train)),
                                                                                            replace=False)]),
                                    targets, real_x, kmax) for _ in range(N_RANDSUB)]
                res[("random_subset", K)] = np.mean(rs, 0)
                for ct in CTRL:
                    cr = []
                    for tw, Mc in zip(ctl_x[ct], ctl_M[ct]):
                        a_c, _ = learn_dictionary(L, fam, tw, train, sub(Mc), K)
                        cr.append(code_overlaps(L, fam, a_c, targets, real_x, kmax))
                    res[(f"learned_{ct}", K)] = np.mean(cr, 0)
                if K == PRIMARY_K:
                    sims_tr, _ = atom_sims(L, fam, a_l, real_x, train)
                    sims_te, _ = atom_sims(L, fam, a_l, real_x, targets)
                    store[(fam, tm)] = dict(train=train, targets=targets, sims_tr=sims_tr, sims_te=sims_te)
            for (typ, K), arr in res.items():
                for j, g in enumerate(targets):
                    o = L.orbs[g]
                    for k in KS_SPARSE:
                        if k <= kmax:
                            rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], dict_type=typ,
                                             K=K, k=k, overlap=float(arr[j, k - 1])))
            if verbose:
                print(f"  {fam} held-out {tm}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    out = dict(df=df, store=store)
    out.update(dict_gates(df, rng, n_boot))
    out.update(composition(L, store, rng, n_boot))
    return out


# ============================================================
# Gates
# ============================================================

def _gate(dd, margin, n_pos, rng, n_boot):
    rows = []
    for fam, g in dd.groupby("family"):
        m, lo, hi, npos, nm = metal_boot(g, "diff", rng, n_boot)
        if m >= margin and lo > 0 and npos >= n_pos:
            v = SUPP
        elif m > M_PARTIAL * 0.5 and lo > 0:
            v = "PARTIAL"
        else:
            v = "NONE"
        rows.append(dict(family=fam, a=g["a"].mean(), b=g["b"].mean(), diff=m, ci_lo=lo, ci_hi=hi, metals_positive=npos,
                         n_metals=nm, verdict=v))
    return pd.DataFrame(rows)


def _pair(df, ta, tb, K, k):
    s = df[(df.K == K) & (df.k == k) & (df.dict_type.isin([ta, tb]))]
    w = s.pivot_table(index=["family", "tm", "system", "hal", "key"], columns="dict_type", values="overlap").reset_index()
    w["a"], w["b"], w["diff"] = w[ta], w[tb], w[ta] - w[tb]
    return w


def dict_gates(df, rng, n_boot):
    g1, v1 = {}, {}
    for ct in CTRL:
        g1[ct] = _gate(_pair(df, "learned", f"learned_{ct}", PRIMARY_K, PRIMARY_KS), M_CTRL, N_POS_CTRL, rng, n_boot)
        v1[ct] = overall(g1[ct])
    g1_ok = all(v == SUPP for v in v1.values())
    g1_part = all(v in (SUPP, "PARTIAL") for v in v1.values())
    g2 = _gate(_pair(df, "learned", "medoid", PRIMARY_K, G2_KS), M_LEARN, N_POS_LEARN, rng, n_boot)
    v2 = overall(g2)
    g2b = _gate(_pair(df, "learned", "random_subset", PRIMARY_K, G2_KS), M_LEARN, N_POS_LEARN, rng, n_boot)
    if g1_ok and v2 == SUPP:
        final = "LEARNS"
    elif g1_ok:
        final = "REPERTOIRE-ONLY"
    elif g1_part:
        final = "PARTIAL"
    else:
        final = "FAILS"
    return dict(g1=g1, v1=v1, g2=g2, v2=v2, g2b=g2b, final=final)


def composition(L, store, rng, n_boot):
    rows = []
    for (fam, tm), st in store.items():
        train, targets, S_tr, S_te = st["train"], st["targets"], st["sims_tr"], st["sims_te"]
        assign = S_tr.argmax(0)
        info = [(L.orbs[g]["key"], L.orbs[g]["hal"], L.orbs[g]["tm"]) for g in train]

        def vote(sel, order=None):
            a = [assign[i] for i in sel]
            if not a:
                return None
            cnt = np.bincount(a, minlength=S_tr.shape[0])
            top = np.flatnonzero(cnt == cnt.max())
            if len(top) == 1 or order is None:
                return int(top[0])
            for i in order:                                  # tie: the lighter neighbour decides
                if assign[i] in top:
                    return int(assign[i])
            return int(top[0])

        for j, g in enumerate(targets):
            o = L.orbs[g]
            s_te = S_te[:, j]
            p0 = vote([i for i, x in enumerate(info) if x[0] == o["key"]])
            p1 = vote([i for i, x in enumerate(info) if x[0] == o["key"] and x[1] == o["hal"]])
            nb = [i for i, x in enumerate(info) if x[0] == o["key"] and x[1] == o["hal"] and GROUP[x[2]] == GROUP[o["tm"]]]
            nb.sort(key=lambda i: (abs(PERIOD[info[i][2]] - PERIOD[o["tm"]]), PERIOD[info[i][2]]))
            p2 = vote(nb, nb) if nb else p1
            rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"],
                             P0=float(s_te[p0]) if p0 is not None else np.nan, P1=float(s_te[p1]) if p1 is not None else np.nan,
                             P2=float(s_te[p2]) if p2 is not None else np.nan, random=float(s_te.mean()), oracle=float(s_te.max()),
                             hit_P0=int(p0 == s_te.argmax()), hit_P1=int(p1 == s_te.argmax()), hit_P2=int(p2 == s_te.argmax())))
    cd = pd.DataFrame(rows)

    def gate(ta, tb):
        d = cd.copy()
        d["a"], d["b"], d["diff"] = d[ta], d[tb], d[ta] - d[tb]
        return _gate(d, M_COMP, N_POS_COMP, rng, n_boot)

    c10, c21 = gate("P1", "P0"), gate("P2", "P1")
    v10, v21 = overall(c10), overall(c21)
    final = "PREDICTS (group chemistry)" if v21 == SUPP else "PREDICTS (key / halogen)" if v10 == SUPP else "NOT PREDICTABLE"
    return dict(comp=cd, c10=c10, c21=c21, v10=v10, v21=v21, comp_final=final)


# ============================================================
# Report and figures
# ============================================================

def tables(A):
    df = A["df"]
    t = df[(df.k == PRIMARY_KS)].groupby(["family", "dict_type", "K"]).overlap.mean().unstack("dict_type")
    return t


def report(A, L, n_control):
    out = []
    P = out.append
    P("=" * 100)
    P("VOCABULARY REPORT  --  entries chosen on five metals, tested on the sixth (leave-one-metal-out)")
    P("=" * 100)
    fams = {f: len(ix) for f, ix in L.fams.items()}
    P(f"systems {len({o['system'] for o in L.orbs})}   families " + ", ".join(f"{f} ({n} orbitals)" for f, n in fams.items()) +
      f"   control draws per type: {n_control}   dictionary size K = {PRIMARY_K}, k = {PRIMARY_KS} atoms combined")
    P("controls  the SAME learning procedure run on weight-matched (R2) or sign-scrambled (S) copies of the training orbitals;"
      " all are tested on the real held-out orbitals")
    P("")
    for name, key, thr in (("G1  MOTIFS ARE LEARNED", "g1", None),):
        P(f"{name}   difference >= {M_CTRL:.2f}, CI lower bound > 0, >= {N_POS_CTRL} of 6 metals positive, in both families")
        P("  control family   learned  control    diff                CI  metals+  verdict")
        for ct in CTRL:
            for _, r in A["g1"][ct].iterrows():
                P(f"  {ct:<7} {r.family:<7} {r.a:7.3f} {r.b:8.3f}  {r['diff']:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  "
                  f"{r.metals_positive}/{r.n_metals}  {r.verdict}")
            P(f"  {ct:<7} overall {A['v1'][ct]}")
    P("")
    P(f"G2  LEARNING HELPS   learned versus medoid dictionary (same K, same start), ONE atom (k = {G2_KS})   difference >= {M_LEARN:.2f}, CI lower > 0, "
      f">= {N_POS_LEARN} of 6 metals positive")
    P("  versus   family  learned    other    diff                CI  metals+  verdict")
    for lab, g in (("medoid", A["g2"]), ("random subset", A["g2b"])):
        for _, r in g.iterrows():
            P(f"  {lab:<13} {r.family:<7} {r.a:7.3f} {r.b:8.3f}  {r['diff']:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  "
              f"{r.metals_positive}/{r.n_metals}  {r.verdict}")
    P(f"  (the verdict that counts is the one against the medoid dictionary: {A['v2']})")
    P("")
    P(f"  FINAL VERDICT: {A['final']}")
    P("    LEARNS = G1 and G2 supported;  REPERTOIRE-ONLY = G1 only (a handful of real orbitals is already as good a dictionary);")
    P("    PARTIAL = weaker combinations;  FAILS = no learned structure beyond the controls.")
    P("")
    P(f"OVERLAP VERSUS DICTIONARY SIZE  (k = {PRIMARY_KS} atoms combined; mean over held-out orbitals)")
    t = tables(A)
    for fam in t.index.get_level_values(0).unique():
        P(f"  {fam}")
        cols = [c for c in ("learned", "medoid", "random_subset", "learned_S", "learned_R2", "full_library") if c in t.columns]
        P("    K    " + "  ".join(f"{c:>13}" for c in cols))
        for K, row in t.loc[fam].iterrows():
            P(f"    {K:<4} " + "  ".join(f"{row[c]:13.3f}" if pd.notna(row[c]) else f"{'':>13}" for c in cols))
        fl = t.loc[fam]["full_library"].dropna()
        if len(fl):
            ref = float(fl.iloc[0])
            ok = [K for K, v in t.loc[fam]["learned"].dropna().items() if v >= 0.95 * ref]
            P(f"    raw library of {int(fl.index[0])} orbitals: {ref:.3f};  smallest learned K reaching 95 % of it: "
              f"{min(ok) if ok else 'none in the tested range'}")
    P("")
    P("C   CAN THE MOTIF BE PREDICTED FROM COMPOSITION?  (k = 1 atom, chosen without seeing the held-out orbital)")
    cd = A["comp"]
    P("  family   random   P0 key   P1 +halogen   P2 +same-group metals   oracle     top-1 atom hit rate P0 / P1 / P2")
    for fam, g in cd.groupby("family"):
        P(f"  {fam:<7} {g.random.mean():7.3f} {g.P0.mean():8.3f} {g.P1.mean():11.3f} {g.P2.mean():21.3f} {g.oracle.mean():9.3f}"
          f"     {g.hit_P0.mean():.2f} / {g.hit_P1.mean():.2f} / {g.hit_P2.mean():.2f}")
    for lab, gt, v in (("P1 over P0", A["c10"], A["v10"]), ("P2 over P1", A["c21"], A["v21"])):
        P(f"  {lab}  (difference >= {M_COMP:.2f}, CI lower > 0, >= {N_POS_COMP} of 6 metals): {v}")
        for _, r in gt.iterrows():
            P(f"      {r.family:<7} diff {r['diff']:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  metals+ {r.metals_positive}/{r.n_metals}  {r.verdict}")
    P(f"  VERDICT: {A['comp_final']}")
    P("")
    P("HOW TO READ THIS")
    P("  * G1 asks whether the dictionary found structure that the controls cannot supply (shape, not just weight).")
    P("  * G2 asks whether a refined entry is better than a real orbital picked as representative.")
    P("  * C asks whether the best entry can be chosen from composition alone, without the held-out orbital.")
    P("  * 36 systems from 6 metals; intervals resample whole metals; the sparse coefficients are oracle-fitted (see header).")
    return "\n".join(out)


def figures(A, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tables(A)
    fams = list(t.index.get_level_values(0).unique())
    styles = {"learned": ("#0072B2", "-", "o", "learned"), "medoid": ("#E69F00", "-", "s", "medoids (no learning)"),
              "random_subset": ("#7f7f7f", "-", "^", "random orbitals"), "learned_S": ("#CC79A7", "--", "v", "learned on sign-scrambled"),
              "learned_R2": ("#D55E00", "--", "d", "learned on weight-matched")}
    fig, axes = plt.subplots(1, len(fams), figsize=(5.2 * len(fams), 4.0), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        tf = t.loc[fam]
        for c, (col, ls, mk, lab) in styles.items():
            if c in tf.columns:
                v = tf[c].dropna()
                ax.plot(v.index, v.values, ls, color=col, marker=mk, ms=4, label=lab)
        fl = tf["full_library"].dropna()
        if len(fl):
            ax.axhline(float(fl.iloc[0]), color="k", lw=0.8, ls=":", label=f"raw library ({int(fl.index[0])} orbitals)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([k for k in tf.index if not (len(fl) and k == fl.index[0])])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("dictionary size K (atoms)")
        ax.set_ylabel(f"overlap with held-out orbital, k = {PRIMARY_KS}")
        ax.set_title(fam)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage10_dictionary_size.png", dpi=200)
    plt.close(fig)
    cd = A["comp"]
    fams = sorted(cd.family.unique())
    fig, axes = plt.subplots(1, len(fams), figsize=(4.8 * len(fams), 3.8), squeeze=False)
    labs = [("random", "random atom"), ("P0", "key"), ("P1", "key + halogen"), ("P2", "+ same-group metals"), ("oracle", "oracle atom")]
    cols = ["#999999", "#56B4E9", "#0072B2", "#009E73", "#000000"]
    for ax, fam in zip(axes[0], fams):
        g = cd[cd.family == fam]
        per = g.groupby("tm")[[c for c, _ in labs]].mean()
        m = per.mean()
        lo, hi = [], []
        for c, _ in labs:
            v = per[c].to_numpy()
            bs = v[np.random.default_rng(0).integers(0, len(v), (2000, len(v)))].mean(1)
            lo.append(m[c] - np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5) - m[c])
        ax.bar(range(len(labs)), [m[c] for c, _ in labs], yerr=[lo, hi], color=cols, capsize=3)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([l for _, l in labs], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("overlap with held-out orbital (k = 1)")
        ax.set_title(f"{fam}: predicting the motif from composition")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage10_composition.png", dpi=200)
    plt.close(fig)


def run(code_dir, basis, out_dir, n_control=2, n_boot=2000, sym_tol=0.30, n_points=40000, seed=0, make_figs=True):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = build_library(code_dir, basis, sym_tol=sym_tol, n_points=n_points, seed=seed)
    rng = np.random.default_rng(seed)
    A = analyse(L, n_control, DICT_KS, n_boot, rng, verbose=True)
    A["df"].to_csv(out / "stage10_results.csv", index=False)
    A["comp"].to_csv(out / "stage10_composition.csv", index=False)
    tables(A).to_csv(out / "stage10_overlap_by_K.csv")
    txt = report(A, L, n_control)
    (out / "stage10_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if make_figs:
        figures(A, out)
    print(f"({time.time() - t0:.0f} s)  files written to {out}")
    return A


# ============================================================
# Self-test: planted worlds
# ============================================================

def plant(L, rule, seed, noise, scramble=False):
    """Overwrite every orbital by a planted one.  rule(orbital) -> motif id; every (symmetry class, id) gets one fixed random
    class vector; the orbital is that vector plus `noise` x a random class vector.  scramble=True flips the signs of the
    symmetry-unique coefficients independently per orbital (magnitudes shared, phases not)."""
    class_cache(L)
    rng = np.random.default_rng(seed)
    bank = {}
    for o in L.orbs:
        B = L.bases[o["ck"]]
        key = (o["ck"], rule(o))
        if key not in bank:
            v = B @ rng.normal(size=B.shape[1])
            bank[key] = v / np.linalg.norm(v)
        r = B @ rng.normal(size=B.shape[1])
        c = bank[key] + noise * r / np.linalg.norm(r)
        if scramble:
            c = twin_S(c, L.orb_cache[o["ck"]], rng)
        c = c / np.linalg.norm(c)
        o["Xc"] = np.stack([T @ c for T in L.Tm[o["family"]]])
    return L


def selftest(fast=True):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and bool(cond)

    print("SELF-TEST on planted synthetic worlds (mechanism checks only)")
    tmp = Path(tempfile.mkdtemp(prefix="dictionary_selftest_"))
    base = tmp / "base"
    base.mkdir()
    make_world(base, "shared", 1)

    def fresh(seed):
        return build_library(base, "medium", n_points=6000, seed=seed, verbose=False)

    nb = 300
    ks = (PRIMARY_K,)
    rngc = np.random.default_rng(0)
    counter = {"n": 0}

    def uniq(o):
        counter["n"] += 1
        return counter["n"]

    print("\n[1] learner mechanics")
    L = fresh(1)
    class_cache(L)
    plant(L, lambda o: o["key"], 1, 0.0)
    fam = next(iter(L.fams))
    idx = L.fams[fam]
    real_x = [o["Xc"] for o in L.orbs]
    M = overlap_matrix(L, fam, real_x)
    tr = [g for g in idx if L.orbs[g]["tm"] != "Fe"]
    pt = [idx.index(g) for g in tr]
    med = kmedoids(M[np.ix_(pt, pt)], 8)
    check(len(set(med.tolist())) == 8, "k-medoids returns 8 distinct medoids")
    a_l, a_m = learn_dictionary(L, fam, real_x, tr, M[np.ix_(pt, pt)], 8)
    s_l, _ = atom_sims(L, fam, a_l, real_x, tr)
    s_m, _ = atom_sims(L, fam, a_m, real_x, tr)
    check(s_l.max(0).sum() >= s_m.max(0).sum() - 1e-9, f"training fit of learned atoms >= medoids ({s_l.max(0).sum():.2f} vs {s_m.max(0).sum():.2f})")
    ck_ok = max(float(np.linalg.norm(class_projector(L, L.orbs[tr[m]]["ck"]) @ a - a)) for m, a in zip(med, a_l))
    check(ck_ok < 1e-8, f"atoms stay in their symmetry class ({ck_ok:.1e})")
    a2, _ = learn_dictionary(L, fam, real_x, tr, M[np.ix_(pt, pt)], 8)
    check(np.allclose(a_l, a2), "learning is deterministic")

    def world(name, rule, noise, seed, scramble=False):
        Lw = fresh(seed)
        class_cache(Lw)
        plant(Lw, rule, seed, noise, scramble)
        t0 = time.time()
        A = analyse(Lw, 1 if fast else 2, ks, nb, np.random.default_rng(seed), kmax=3)
        print(f"   [{name}] G1 vs S {A['v1']['S']}, vs R2 {A['v1']['R2']}; G2 {A['v2']}; verdict {A['final']};  composition {A['comp_final']}"
              f"   ({time.time() - t0:.0f} s)")
        for ct in CTRL:
            print("      vs", ct, " diff", np.round(A["g1"][ct]["diff"].values, 3))
        print("      vs medoid diff", np.round(A["g2"]["diff"].values, 3),
              " P1-P0", np.round(A["c10"]["diff"].values, 3), " P2-P1", np.round(A["c21"]["diff"].values, 3))
        return A

    rg = np.random.default_rng(7)
    mot = {}

    def rnd_motif(M_):
        def f(o):
            k = (o["system"], o["key"])
            if k not in mot:
                mot[k] = int(rg.integers(M_))
            return mot[k]
        return f

    print("\n[2] noisy motifs, motif choice random: learning should denoise (must be LEARNS; composition must NOT predict)")
    A = world("noisy", rnd_motif(3), 0.8, 2)
    check(A["final"] == "LEARNS", f"verdict {A['final']}")
    check(A["comp_final"] == "NOT PREDICTABLE", f"composition {A['comp_final']}")

    print("\n[3] clean motifs: a handful of real orbitals is already the dictionary (must be REPERTOIRE-ONLY)")
    A = world("clean", rnd_motif(3), 0.05, 3)
    check(A["final"] == "REPERTOIRE-ONLY", f"verdict {A['final']}")

    print("\n[4] independent orbitals everywhere (must FAIL)")
    A = world("independent", uniq, 0.0, 4)
    check(A["final"] == "FAILS", f"verdict {A['final']}")
    check(A["comp_final"] == "NOT PREDICTABLE", f"composition {A['comp_final']}")

    print("\n[5] magnitude-only world: shared weights, independent random signs (must NOT pass G1)")
    A = world("magnitude-only", lambda o: o["key"], 0.0, 5, scramble=True)
    check(A["final"] in ("FAILS", "PARTIAL") and A["v1"]["S"] != SUPP, f"verdict {A['final']}, vs S {A['v1']['S']}")

    print("\n[6] motif set by key + halogen (composition test must find key/halogen, not group)")
    A = world("key+halogen", lambda o: (o["key"], o["hal"]), 0.1, 6)
    check(A["comp_final"] == "PREDICTS (key / halogen)", f"composition {A['comp_final']}")

    print("\n[7] motif set by key + metal group (composition test must find group chemistry)")
    A = world("key+group", lambda o: (o["key"], GROUP[o["tm"]]), 0.1, 7)
    check(A["comp_final"] == "PREDICTS (group chemistry)", f"composition {A['comp_final']}")

    print("\n[8] leakage: the held-out metal's own orbitals cannot change its dictionary or its composition predictions")
    Lw = fresh(8)
    class_cache(Lw)
    plant(Lw, rnd_motif(3), 8, 0.5)
    fam = next(iter(Lw.fams))
    idx = Lw.fams[fam]
    rx = [o["Xc"] for o in Lw.orbs]
    M = overlap_matrix(Lw, fam, rx)
    tr = [g for g in idx if Lw.orbs[g]["tm"] != "Fe"]
    pt = [idx.index(g) for g in tr]
    a1, _ = learn_dictionary(Lw, fam, rx, tr, M[np.ix_(pt, pt)], 8)
    rx2 = [x.copy() for x in rx]
    rr = np.random.default_rng(3)
    for g in idx:
        if Lw.orbs[g]["tm"] == "Fe":
            rx2[g] = rr.normal(size=rx2[g].shape)
    M2 = overlap_matrix(Lw, fam, rx2)
    a2, _ = learn_dictionary(Lw, fam, rx2, tr, M2[np.ix_(pt, pt)], 8)
    check(np.allclose(a1, a2), "dictionary identical when the held-out metal's orbitals are replaced by noise")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage10_output")
    ap.add_argument("--n-control", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ridge", type=float, default=RIDGE)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    globals()["RIDGE"] = a.ridge
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_control, a.n_boot, a.sym_tol, a.n_points, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
