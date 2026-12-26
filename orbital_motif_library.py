#!/usr/bin/env python3
"""
Recurrence of orbital shapes across metals: sparse expression from a library of real orbitals.

For every target orbital the library holds the codes of other systems of the same family, each
with all its lattice-symmetry copies.  The target is approximated by k library codes chosen by
orthogonal matching pursuit in the real-space metric of the target geometry.  Score = real-space
overlap with the true orbital.  The coefficients are fitted with the true orbital, so this measures
whether the library can express an orbital.

Libraries   other_metal (primary), same_metal, all_other
Control     random codes in the same symmetry class, with the same symmetry copies
Primary test (fixed in advance)  library other_metal, k = 3, difference real - control per family,
            95 % CI by resampling the six metals.  SUPPORTED: difference >= 0.10, CI lower bound > 0,
            >= 5 of 6 metals positive, in both families.
Motif atlas average-linkage clusters of the pairwise gauge-free overlap (descriptive).

The module also holds the shared library loader, the matching pursuit and the metal bootstrap.

Output   stage9_sparse_overlaps.csv, stage9_gate.csv, stage9_motifs.csv, stage9_report.txt, figures

Usage    python orbital_motif_library.py --selftest
         python orbital_motif_library.py --codes orbital_code_output --basis medium --output stage9_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_frame import (GENERATORS, _ideal_positions, group_ops, load_codes, make_synthetic, parity_info,
                             process_system, transform_code)
from symmetry_reduced_code import Operators, closure, gram, reduced_basis

MODES = ("other_metal", "same_metal", "all_other")
PRIMARY_MODE, PRIMARY_K = "other_metal", 3
KS = (1, 2, 3, 5, 8)
MARGIN, MARGIN_PARTIAL, N_METALS_POS = 0.10, 0.03, 5
MOTIF_THR, MOTIF_METALS = 0.60, 3
METAL_COL = {"Fe": "#E69F00", "Co": "#56B4E9", "Ru": "#009E73", "Rh": "#CC79A7", "Os": "#0072B2", "Ir": "#D55E00"}


# ============================================================
# Library of fingerprints
# ============================================================

class Library:
    pass


def build_library(code_dir, basis, sym_tol=0.30, n_points=40000, seed=0, verbose=True):
    systems, _ = load_codes(code_dir, basis)
    if not systems:
        raise SystemExit("no usable systems")
    rng = np.random.default_rng(seed)
    ops_by_kind = {k: group_ops(k) for k in ("square", "rect")}
    L = Library()
    L.orbs, L.A, L.Wh, L.opers, L.bases, L.gops = [], {}, {}, {}, {}, {}
    for sd in systems:
        fam, spec = sd["family"], sd["spec"]
        kind = spec["kind"]
        N, E = len(sd["xyz"]), len(sd["exps"])
        if fam not in L.opers:
            L.opers[fam] = Operators(spec, N, E, int((sd["role"] == 0).sum()))
            L.gops[fam] = ops_by_kind[kind]
        res = process_system(sd, ops_by_kind)
        A = gram(res["poss"][0], sd["exps"], rng, n_points)
        L.A[sd["name"]] = A
        w, V = np.linalg.eigh((A + A.T) / 2)
        L.Wh[sd["name"]] = (V * np.sqrt(np.maximum(w, 0.0))) @ V.T
        for j, key in enumerate(sd["keys"]):
            Xc = res["codes"][:, :, j]
            pi = parity_info(Xc, ops_by_kind[kind], kind, sym_tol)
            names = ["z", "x", "y"] + (["swap"] if kind == "square" else [])
            gens = [(n, GENERATORS[n], pi[f"p_{n}"]) for n in names if pi[f"p_{n}"] != 0]
            H = closure(gens)
            if H is None:
                H = closure([g for g in gens if g[0] != "swap"])
            ck = (fam, pi["signature"])
            if ck not in L.bases:
                L.bases[ck] = reduced_basis(L.opers[fam], H)[0]
            L.orbs.append(dict(system=sd["name"], family=fam, tm=sd["tm"], hal=sd["halogen"], key=key, Xc=Xc, ck=ck,
                               sig=pi["signature"]))
        if verbose:
            print(f"  {sd['name']}: loaded", flush=True)
    L.fams = {}
    for i, o in enumerate(L.orbs):
        L.fams.setdefault(o["family"], []).append(i)
    L.Tm = {f: None for f in L.fams}
    L.nops = {f: len(L.gops[f]) for f in L.fams}
    L.D = {f: L.orbs[ix[0]]["Xc"].shape[1] for f, ix in L.fams.items()}
    return L


def twins(L, rng):
    """One random fingerprint per orbital inside its symmetry class, with its symmetry copies (a list aligned with L.orbs)."""
    for f in L.fams:
        if L.Tm[f] is None:
            L.Tm[f] = [L.opers[f].T(g) for g in L.gops[f]]
    out = []
    for o in L.orbs:
        B = L.bases[o["ck"]]
        c = B @ rng.normal(size=B.shape[1])
        c /= np.linalg.norm(c)
        out.append(np.stack([T @ c for T in L.Tm[o["family"]]]))
    return out


# ============================================================
# Sparse generation
# ============================================================

def omp(t, U, kmax):
    """t unit target (D,), U (n, D) unit rows.  Overlap (cosine) between t and its projection on the span of the k greedily
    chosen atoms, for k = 1..kmax."""
    r, chosen, out = t.copy(), [], []
    for _ in range(kmax):
        c = np.abs(U @ r)
        if chosen:
            c[chosen] = -1.0
        chosen.append(int(np.argmax(c)))
        S = U[chosen]
        coef, *_ = np.linalg.lstsq(S.T, t, rcond=None)
        proj = S.T @ coef
        r = t - proj
        out.append(float(np.linalg.norm(proj)))
    return out


def _unit_rows(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-300)


def mode_index(L, fam, s, mode):
    idx = L.fams[fam]
    tm = next(L.orbs[i]["tm"] for i in idx if L.orbs[i]["system"] == s)
    if mode == "other_metal":
        keep = [i for i in idx if L.orbs[i]["tm"] != tm]
    elif mode == "same_metal":
        keep = [i for i in idx if L.orbs[i]["tm"] == tm and L.orbs[i]["system"] != s]
    else:
        keep = [i for i in idx if L.orbs[i]["system"] != s]
    return keep


def sparse_test(L, n_control, kmax, rng, verbose=True, library_override=None):
    """Returns a DataFrame: one row per (target orbital, library mode, k) with the real and the control overlap."""
    rows = []
    draws = [twins(L, rng) for _ in range(n_control)]
    real_all = [o["Xc"] for o in L.orbs]
    if library_override is not None:
        real_all = library_override
    for fam, idx in L.fams.items():
        nops = L.nops[fam]
        pos = {g: n for n, g in enumerate(idx)}
        atoms_real = np.concatenate([real_all[g] for g in idx])
        atoms_ctrl = [np.concatenate([d[g] for g in idx]) for d in draws]
        for s in sorted({L.orbs[g]["system"] for g in idx}):
            W = L.Wh[s]
            Ur = _unit_rows(atoms_real @ W)
            Uc = [_unit_rows(a @ W) for a in atoms_ctrl]
            targets = [g for g in idx if L.orbs[g]["system"] == s]
            for mode in MODES:
                keep = mode_index(L, fam, s, mode)
                if not keep:
                    continue
                rowsel = np.array([pos[g] * nops + c for g in keep for c in range(nops)])
                for g in targets:
                    t = L.orbs[g]["Xc"][0] @ W
                    t = t / np.linalg.norm(t)
                    real = omp(t, Ur[rowsel], kmax)
                    ctrl = np.array([omp(t, u[rowsel], kmax) for u in Uc]) if Uc else np.full((1, kmax), np.nan)
                    for k in range(kmax):
                        rows.append(dict(family=fam, system=s, tm=L.orbs[g]["tm"], hal=L.orbs[g]["hal"], key=L.orbs[g]["key"],
                                         mode=mode, k=k + 1, real=real[k], control=float(ctrl[:, k].mean()),
                                         control_sd=float(ctrl[:, k].std())))
        if verbose:
            print(f"  sparse test {fam}: done", flush=True)
    df = pd.DataFrame(rows)
    df["diff"] = df.real - df.control
    return df


def metal_boot(df, col, rng, n_boot):
    """Mean of col over targets, CI by resampling whole metals; also the number of metals with a positive mean."""
    per = df.groupby("tm")[col].mean()
    v = per.to_numpy()
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    bs = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((v > 0).sum()), len(v)


def gate_rows(res, rng, n_boot):
    rows = []
    sub = res[(res["mode"] == PRIMARY_MODE) & (res.k == PRIMARY_K)]
    for fam, g in sub.groupby("family"):
        m, lo, hi, npos, nm = metal_boot(g, "diff", rng, n_boot)
        if m >= MARGIN and lo > 0 and npos >= N_METALS_POS:
            v = "SUPPORTED"
        elif m > MARGIN_PARTIAL and lo > 0:
            v = "PARTIAL"
        else:
            v = "NONE"
        rows.append(dict(family=fam, k=PRIMARY_K, real=g.real.mean(), control=g.control.mean(), diff=m, ci_lo=lo, ci_hi=hi,
                         metals_positive=npos, n_metals=nm, share_real_ge_0p8=float((g.real >= 0.8).mean()),
                         share_control_ge_0p8=float((g.control >= 0.8).mean()), verdict=v))
    return pd.DataFrame(rows)


def overall(gate):
    v = list(gate.verdict)
    if all(x == "SUPPORTED" for x in v):
        return "SUPPORTED"
    if any(x == "SUPPORTED" for x in v) or all(x in ("PARTIAL", "SUPPORTED") for x in v):
        return "PARTIAL"
    return "NONE"


# ============================================================
# Motif atlas
# ============================================================

def overlap_matrix(L, fam, xcs):
    """Symmetrised gauge-free overlap between all orbitals of one family; xcs = list of (nops, D) arrays aligned with L.orbs."""
    idx = L.fams[fam]
    n = len(idx)
    systems = sorted({L.orbs[g]["system"] for g in idx})
    a0 = np.stack([xcs[g][0] for g in idx])
    dirm = np.zeros((n, n))
    for s in systems:
        cols = [j for j, g in enumerate(idx) if L.orbs[g]["system"] == s]
        W = L.Wh[s]
        WA = _unit_rows(a0 @ W)
        V = np.concatenate([xcs[idx[j]] for j in cols]) @ W
        V = _unit_rows(V)
        sims = np.abs(WA @ V.T).reshape(n, len(cols), L.nops[fam]).max(-1)
        dirm[:, cols] = sims
    M = 0.5 * (dirm + dirm.T)
    np.fill_diagonal(M, 1.0)
    return M


def motif_stats(L, fam, M):
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from scipy.spatial.distance import squareform
    idx = L.fams[fam]
    D = np.clip(1.0 - M, 0.0, None)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform((D + D.T) / 2, checks=False), method="average")
    lab = fcluster(Z, t=1.0 - MOTIF_THR, criterion="distance")
    tms = np.array([L.orbs[g]["tm"] for g in idx])
    sizes = pd.Series(lab).value_counts()
    shared = [c for c in sizes.index if len(set(tms[lab == c])) >= MOTIF_METALS]
    n_in_shared = int(sum(sizes[c] for c in shared))
    multi = [c for c in sizes.index if sizes[c] >= 2]
    return dict(family=fam, n_orbitals=len(idx), n_clusters=int(len(sizes)), n_singletons=int((sizes == 1).sum()),
                n_multi=len(multi), n_shared_motifs=len(shared), share_in_shared=n_in_shared / len(idx),
                largest=int(sizes.max())), lab, leaves_list(Z)


def motif_test(L, n_control, rng):
    rows, store = [], {}
    real_x = [o["Xc"] for o in L.orbs]
    for fam in L.fams:
        M = overlap_matrix(L, fam, real_x)
        st, lab, order = motif_stats(L, fam, M)
        st["source"] = "real"
        rows.append(st)
        store[fam] = (M, lab, order)
        for d in range(n_control):
            tw = twins(L, rng)
            st_c, _, _ = motif_stats(L, fam, overlap_matrix(L, fam, tw))
            st_c["source"] = f"control{d}"
            rows.append(st_c)
    return pd.DataFrame(rows), store


# ============================================================
# Figures
# ============================================================

def figures(L, res, mot_store, out_dir, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
    fams = sorted(L.fams)
    fig, axes = plt.subplots(1, len(fams), figsize=(4.0 * len(fams), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    style = {("other_metal", "real"): ("#0072B2", "-", "o"), ("other_metal", "control"): ("#D55E00", "--", "s"),
             ("same_metal", "real"): ("#009E73", "-", "^"), ("same_metal", "control"): ("0.45", "--", "v")}
    lab = {"other_metal": "other metals", "same_metal": "same metal, other halogens"}
    for ax, f in zip(axes, fams):
        for mode in ("other_metal", "same_metal"):
            g = res[(res.family == f) & (res["mode"] == mode)]
            for src in ("real", "control"):
                c, ls, mk = style[(mode, src)]
                m = g.groupby("k")[src].mean()
                ax.plot(m.index, m.values, ls=ls, color=c, marker=mk, ms=4, lw=1.4,
                        label=f"{lab[mode]}: " + ("real library" if src == "real" else "random library"))
                if src == "real" and mode == "other_metal":
                    lo, hi = [], []
                    for k in m.index:
                        _, l_, h_, _, _ = metal_boot(g[g.k == k], "real", rng, 500)
                        lo.append(l_)
                        hi.append(h_)
                    ax.fill_between(m.index, lo, hi, color=c, alpha=0.18, lw=0)
        ax.axvline(PRIMARY_K, color="0.6", lw=0.7, ls=":")
        ax.set_title(f)
        ax.set_xlabel("number of library fingerprints combined (k)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("overlap with the true orbital")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(out_dir / "stage9_sparse_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(fams), figsize=(4.4 * len(fams), 4.6))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, fams):
        M, labs, order = mot_store[f]
        idx = L.fams[f]
        Mo = M[np.ix_(order, order)]
        ax.imshow(Mo, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{f}: overlap of all {len(idx)} orbitals, clustered", fontsize=9)
        tms = [L.orbs[idx[i]]["tm"] for i in order]
        for i, m in enumerate(tms):
            ax.add_patch(plt.Rectangle((-2.6, i - 0.5), 1.8, 1, color=METAL_COL.get(m, "k"), clip_on=False, lw=0))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="s", ls="", color=METAL_COL[m], label=m) for m in METAL_COL],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0.02, 0.04, 1, 1))
    fig.savefig(out_dir / "stage9_atlas.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main run
# ============================================================

def run(code_dir, basis, out_dir, n_control=10, n_boot=2000, sym_tol=0.30, n_points=40000, kmax=8, seed=0,
        make_figs=True, quiet=False, verbose=True, lib=None):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        lines.append(s)
        if not quiet:
            print(s, flush=True)

    L = lib or build_library(code_dir, basis, sym_tol, n_points, seed, verbose=verbose and not quiet)
    rng = np.random.default_rng(seed + 1)
    res = sparse_test(L, n_control, kmax, rng, verbose=verbose and not quiet)
    res.to_csv(out_dir / "stage9_sparse_overlaps.csv", index=False)
    gate = gate_rows(res, rng, n_boot)
    gate.to_csv(out_dir / "stage9_gate.csv", index=False)
    ov = overall(gate)
    mot, store = motif_test(L, min(n_control, 5), rng)
    mot.to_csv(out_dir / "stage9_motifs.csv", index=False)

    say("=" * 96)
    say("RECURRENCE REPORT  --  are orbitals expressed by orbitals of other metals?")
    say("=" * 96)
    say("systems " + str(len({o["system"] for o in L.orbs})) + "   families " + ", ".join(
        f"{f} (d={L.D[f]}, {len(L.fams[f])} orbitals, {L.nops[f]} symmetry copies)" for f in sorted(L.fams)))
    say(f"control draws: {n_control} random libraries (one random fingerprint per library orbital, same symmetry class)")
    say()
    say(f"PRIMARY TEST  library = other metals, k = {PRIMARY_K} combined fingerprints, difference of mean overlap (real - random library)")
    say(f"  SUPPORTED needs difference >= {MARGIN:.2f}, CI lower bound > 0 (resampling the 6 metals) and >= {N_METALS_POS} of 6 metals positive, "
        f"in both families")
    say(f"  {'family':<7}{'real':>7}{'random':>8}{'diff':>8}{'CI':>18}{'metals+':>9}{'real>=0.8':>11}{'rand>=0.8':>11}  verdict")
    for _, r in gate.iterrows():
        say(f"  {r.family:<7}{r.real:>7.3f}{r.control:>8.3f}{r['diff']:>+8.3f}{f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]':>18}"
            f"{int(r.metals_positive):>6}/{int(r.n_metals)}{r.share_real_ge_0p8:>11.2f}{r.share_control_ge_0p8:>11.2f}  {r.verdict}")
    say(f"  OVERALL: {ov}")

    say()
    say("OVERLAP BY LIBRARY AND NUMBER OF COMBINED FINGERPRINTS  (mean over target orbitals; random-library control in brackets)")
    for fam in sorted(L.fams):
        say(f"  {fam}")
        say(f"    {'library':<13}" + "".join(f"{'k=' + str(k):>15}" for k in KS if k <= kmax))
        for mode in MODES:
            g = res[(res.family == fam) & (res["mode"] == mode)]
            if g.empty:
                continue
            cells = []
            for k in KS:
                if k > kmax:
                    continue
                gk = g[g.k == k]
                cells.append(f"{gk.real.mean():.2f} ({gk.control.mean():.2f})")
            say(f"    {mode:<13}" + "".join(f"{c:>15}" for c in cells))

    say()
    say("HOW OFTEN A NEAR-IDENTICAL FINGERPRINT EXISTS ELSEWHERE  (k = 1, library = other metals): share of orbitals with overlap >= 0.5 / >= 0.8")
    say(f"  {'family':<7}{'>=0.5 real':>12}{'>=0.5 rand':>12}{'>=0.8 real':>12}{'>=0.8 rand':>12}")
    for fam in sorted(L.fams):
        g = res[(res.family == fam) & (res["mode"] == PRIMARY_MODE) & (res.k == 1)]
        say(f"  {fam:<7}{(g.real >= 0.5).mean():>12.2f}{(g.control >= 0.5).mean():>12.2f}"
            f"{(g.real >= 0.8).mean():>12.2f}{(g.control >= 0.8).mean():>12.2f}")

    say()
    say("PER HELD-OUT METAL  mean overlap at k = 3, library = other metals (real / random)")
    sub = res[(res["mode"] == PRIMARY_MODE) & (res.k == PRIMARY_K)]
    pm = sub.groupby(["tm", "family"])[["real", "control"]].mean().unstack("family")
    say(f"  {'metal':<6}" + "".join(f"{f:>16}" for f in sorted(L.fams)))
    for m in pm.index:
        say(f"  {m:<6}" + "".join(f"{pm.loc[m, ('real', f)]:.2f} / {pm.loc[m, ('control', f)]:.2f}".rjust(16) for f in sorted(L.fams)))

    say()
    say(f"MOTIF ATLAS  average-linkage clusters of the pairwise overlap, motif = mean overlap >= {MOTIF_THR:.1f}; SHARED = orbitals of >= {MOTIF_METALS} metals")
    say(f"  {'family':<7}{'source':<9}{'clusters':>9}{'singletons':>11}{'shared motifs':>14}{'orbitals in shared':>20}{'largest':>9}")
    for fam in sorted(L.fams):
        r = mot[(mot.family == fam) & (mot.source == "real")].iloc[0]
        c = mot[(mot.family == fam) & (mot.source != "real")]
        say(f"  {fam:<7}{'real':<9}{r.n_clusters:>9}{r.n_singletons:>11}{r.n_shared_motifs:>14}{r.share_in_shared:>20.2f}{r.largest:>9}")
        say(f"  {'':<7}{'random':<9}{c.n_clusters.mean():>9.1f}{c.n_singletons.mean():>11.1f}{c.n_shared_motifs.mean():>14.1f}"
            f"{c.share_in_shared.mean():>20.2f}{c.largest.mean():>9.1f}")
    say("  (random = mean over the control draws.  Same-metal siblings that stay unchanged form motifs of ONE metal; only multi-metal "
        "motifs count as shared.)")

    say()
    say("HOW TO READ THIS")
    say("  * The atoms and coefficients are fitted USING the true orbital: this is an expressiveness test.  Choosing the atoms "
        "from part of the orbital is tested by orbital_motif_completion.py.")
    say("  * A random function of the same symmetry is an easy control.  Read the absolute overlaps too: overlap 0.5 is a different orbital, "
        "0.8 a recognisably similar one, 0.95 nearly the same.")
    say("  * 36 systems from 6 metals; targets within a metal are not independent, hence the metal-level intervals.  Libraries other than the "
        "primary one, the motif atlas and the thresholds shown are descriptive.")
    say(f"({time.time() - t0:.0f} s)  files written to {out_dir}")
    (out_dir / "stage9_report.txt").write_text("\n".join(lines), encoding="utf-8")
    if make_figs:
        figures(L, res, store, out_dir, rng)
    return dict(res=res, gate=gate, overall=ov, motifs=mot, lib=L)


# ============================================================
# Self-test on planted worlds
# ============================================================

def make_world(root, mode, seed):
    """shared: every system holds the same orbitals up to noise.  independent: fresh random symmetric orbitals per system.
    mixture: each orbital is a random combination of 3 of 8 shared motifs."""
    truth = make_synthetic(root, "medium", seed=seed, noise=0.10, chem=0.0)
    if mode == "shared":
        return
    rng = np.random.default_rng(seed + 99)
    weights = {"ha": lambda G: 1.0, "hb": lambda G: G[2, 2], "la": lambda G: G[0, 0], "lb": None}
    bank = {}
    for name, T in truth.items():
        spec, role, keys = T["spec"], T["role"], T["keys"]
        ops = group_ops(spec["kind"])
        ideal = _ideal_positions(spec, 1.0)
        from canonical_frame import _project, lattice_order
        N, E = len(role), 4
        cols = []
        for k in keys:
            def draw():
                b = rng.normal(size=(N, E, 9))
                return _project(b, ops, role, spec, ideal, weights[k]) if weights[k] else b
            if mode == "independent":
                v = draw()
            else:
                if (spec["kind"], k) not in bank:
                    bank[(spec["kind"], k)] = [draw() for _ in range(8)]
                pick = rng.choice(8, 3, replace=False)
                v = sum(rng.normal() * bank[(spec["kind"], k)][i] / np.linalg.norm(bank[(spec["kind"], k)][i]) for i in pick)
            cols.append(v / np.linalg.norm(v))
        C4 = np.stack(cols, axis=-1)
        C4n = transform_code(C4, T["R"], T["perm"]) * T["sgn"]
        p = Path(root) / f"code_medium_{name}.npz"
        with np.load(p, allow_pickle=True) as d:
            dd = {k: d[k] for k in d.files}
        dd["C"] = C4n.reshape(N * E * 9, len(keys))
        np.savez_compressed(p, **dd)


def selftest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and bool(cond)

    print("SELF-TEST on planted synthetic worlds (mechanism checks only)")
    tmp = Path(tempfile.mkdtemp(prefix="library_selftest_"))

    print("\n[1] matching pursuit recovers a planted 2-atom combination")
    rng = np.random.default_rng(0)
    U = _unit_rows(rng.normal(size=(50, 30)))
    t = 0.6 * U[3] + 0.8 * U[7]
    t /= np.linalg.norm(t)
    o = omp(t, U, 3)
    check(o[1] > 0.9999 and o[0] < 0.9999, f"k=1 {o[0]:.3f}, k=2 {o[1]:.5f}")
    check(all(o[i] <= o[i + 1] + 1e-12 for i in range(2)), "overlap never decreases with k")

    def world(mode, seed, n_control=4):
        d = tmp / f"{mode}{seed}"
        d.mkdir()
        make_world(d, mode, seed)
        return run(d, "medium", d / "out", n_control=n_control, n_boot=500, n_points=6000, kmax=8, seed=seed,
                   make_figs=(mode == "shared" and seed == 1) or (mode == "mixture"), quiet=True)

    print("\n[2] shared world: the same orbitals in every system (must be SUPPORTED)")
    r = world("shared", 1)
    print(r["gate"][["family", "real", "control", "diff", "ci_lo", "metals_positive", "verdict"]].round(3).to_string(index=False))
    check(r["overall"] == "SUPPORTED", f"overall {r['overall']}")
    g1 = r["res"][(r["res"]["mode"] == PRIMARY_MODE) & (r["res"].k == 1)]
    check(g1.real.mean() > 0.9, f"k=1 overlap with the other metals' library = {g1.real.mean():.3f}")
    check(g1.control.mean() < 0.7, f"random library k=1 = {g1.control.mean():.3f}")
    m = r["motifs"]
    sh = m[m.source == "real"].share_in_shared.mean()
    shc = m[m.source != "real"].share_in_shared.mean()
    check(sh > 0.8 and shc < 0.2, f"share of orbitals in shared motifs: real {sh:.2f}, random {shc:.2f}")
    for f in ["stage9_report.txt", "stage9_gate.csv", "stage9_sparse_overlaps.csv", "stage9_motifs.csv",
              "stage9_sparse_curves.png", "stage9_atlas.png"]:
        check((tmp / "shared1" / "out" / f).exists(), f"wrote {f}")

    print("\n[3] independent world: fresh random orbitals in every system (must be NONE; 3 seeds)")
    diffs, verd = [], []
    for sd in (2, 3, 4):
        rr = world("independent", sd)
        verd.append(rr["overall"])
        diffs += list(rr["gate"]["diff"])
    print("  verdicts", verd, " differences", np.round(diffs, 3))
    check(all(v == "NONE" for v in verd), "no false SUPPORTED/PARTIAL")
    check(max(abs(x) for x in diffs) < 0.08, f"largest |difference| = {max(abs(x) for x in diffs):.3f}")

    print("\n[4] mixture world: each orbital = 3 of 8 shared motifs (real library must beat random at large k)")
    r4 = world("mixture", 5)
    res = r4["res"]
    g = res[res["mode"] == PRIMARY_MODE].groupby(["family", "k"])[["real", "control"]].mean()
    print(g.round(3).unstack("family").to_string())
    d8 = [g.loc[(f, 8), "real"] - g.loc[(f, 8), "control"] for f in sorted(r4["lib"].fams)]
    d1 = [g.loc[(f, 1), "real"] - g.loc[(f, 1), "control"] for f in sorted(r4["lib"].fams)]
    check(all(x > 0.10 for x in d8), f"k=8 real minus random = {np.round(d8, 3)}")
    r3 = [g.loc[(f, 3), "real"] for f in sorted(r4["lib"].fams)]
    r1 = [g.loc[(f, 1), "real"] for f in sorted(r4["lib"].fams)]
    r8 = [g.loc[(f, 8), "real"] for f in sorted(r4["lib"].fams)]
    check(all(a < b < c for a, b, c in zip(r1, r3, r8)) and all(c > 0.95 for c in r8),
          f"real overlap rises with k and reaches the planted 3-of-8 structure: k=1 {np.round(r1, 2)}, k=3 {np.round(r3, 2)}, k=8 {np.round(r8, 2)}")
    check(r4["overall"] == "SUPPORTED", f"mixture world is a recurring world: overall {r4['overall']}")

    print("\n[5] leakage: scrambling the target's own metal's other systems cannot change an 'other metals' result")
    d = tmp / "leak"
    d.mkdir()
    make_world(d, "shared", 7)
    L = build_library(d, "medium", n_points=4000, seed=7, verbose=False)
    r_a = sparse_test(L, 2, 3, np.random.default_rng(1), verbose=False)
    s0 = "Fe4Cl9"
    ov = [o["Xc"].copy() for o in L.orbs]
    rngs = np.random.default_rng(5)
    for i, o in enumerate(L.orbs):
        if o["tm"] == "Fe" and o["system"] != s0:
            ov[i] = rngs.normal(size=ov[i].shape)
    r_b = sparse_test(L, 2, 3, np.random.default_rng(1), verbose=False, library_override=ov)
    a = r_a[(r_a.system == s0) & (r_a["mode"] == "other_metal")].real.to_numpy()
    b = r_b[(r_b.system == s0) & (r_b["mode"] == "other_metal")].real.to_numpy()
    check(len(a) > 0 and np.allclose(a, b), f"max change {np.abs(a - b).max():.2e}")
    a2 = r_a[(r_a.system == s0) & (r_a["mode"] == "same_metal")].real.to_numpy()
    b2 = r_b[(r_b.system == s0) & (r_b["mode"] == "same_metal")].real.to_numpy()
    check(not np.allclose(a2, b2), "... while the same-metal result does change (the scramble is real)")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage9_output")
    ap.add_argument("--n-control", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_control, a.n_boot, a.sym_tol, a.n_points, a.kmax, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
