#!/usr/bin/env python3
"""
Recurrence of orbital shapes against controls built from the real orbitals.

Repeats the primary test of orbital_motif_library.py against harder control libraries.  Every
control orbital is built from one library orbital only, stays in its symmetry class and gets the
same lattice-symmetry copies.
    C1  random in class        random code in the same symmetry class
    R2  weight-matched random  random in class, rescaled so that the weight on metal and halogen
                               atoms at every exponent equals that of the real orbital
    S   sign-scrambled         the real orbital with the sign of every symmetry-unique coefficient
                               flipped at random: magnitudes kept, nodal pattern destroyed

Primary test (fixed in advance)  library = other metals, k = 3, difference real - control per
    family, 95 % CI by resampling the six metals.  SUPPORTED: difference >= 0.10, CI lower bound > 0,
    >= 5 of 6 metals positive, in both families; applied to each control.
    SURVIVES = SUPPORTED against both R2 and S.

Also reported: overlap against library size (number of other metals, number of orbitals) and the
motif atlas for real and control orbitals.

Output   stage9b_main.csv, stage9b_gate.csv, stage9b_growth.csv, stage9b_motifs.csv, stage9b_report.txt, figures

Usage    python orbital_motif_control.py --selftest
         python orbital_motif_control.py --codes orbital_code_output --basis medium --output stage9b_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_frame import GENERATORS
from orbital_motif_library import (KS, MARGIN, MARGIN_PARTIAL, METAL_COL, MODES, N_METALS_POS, PRIMARY_K, PRIMARY_MODE,
                                   _unit_rows, build_library, gate_rows, make_world, metal_boot, motif_stats, mode_index,
                                   omp, overlap_matrix, overall, twins)
from symmetry_reduced_code import closure

CTYPES = ("C1", "R2", "S")
SIGVAL = {"+": 1, "-": -1, "?": 0}
SCORE = {"SUPPORTED": 2, "PARTIAL": 1, "NONE": 0}


# ============================================================
# Symmetry-class orbit decomposition
# ============================================================

def class_projector(L, ck):
    fam, sig = ck
    kind = "square" if len(L.gops[fam]) == 16 else "rect"
    names = ["z", "x", "y"] + (["swap"] if kind == "square" else [])
    gens = [(n, GENERATORS[n], SIGVAL[ch]) for n, ch in zip(names, sig) if SIGVAL[ch] != 0]
    H = closure(gens)
    if H is None:
        H = closure([g for g in gens if g[0] != "swap"])
    ops = L.opers[fam]
    P = sum(chi * ops.T(h) for h, chi in H) / len(H)
    return (P + P.T) / 2


def orbit_basis(P):
    """Rows: one unit vector per orbit of symmetry-equivalent coordinates (signed).  Ob.T @ Ob == P, Ob @ Ob.T == 1."""
    nrm = np.linalg.norm(P, axis=0)
    cols = np.where(nrm > 1e-8)[0]
    V = P[:, cols] / nrm[cols]
    first = np.argmax(np.abs(V) > 1e-6, axis=0)          # first clearly non-zero entry fixes the sign (robust to ties)
    V = V * np.sign(V[first, np.arange(V.shape[1])])
    seen, keep = {}, []
    for t in range(V.shape[1]):
        k = (np.round(V[:, t], 5) + 0.0).tobytes()
        if k not in seen:
            seen[k] = t
            keep.append(t)
    return V[:, keep].T


def class_cache(L):
    if not hasattr(L, "orb_cache"):
        L.orb_cache = {}
    for o in L.orbs:
        if o["ck"] not in L.orb_cache:
            L.orb_cache[o["ck"]] = orbit_basis(class_projector(L, o["ck"]))
    for f in L.fams:
        if L.Tm[f] is None:
            L.Tm[f] = [L.opers[f].T(g) for g in L.gops[f]]
    if not hasattr(L, "blk"):
        L.blk = {}
        for f in L.fams:
            op = L.opers[f]
            atom = np.repeat(np.arange(op.N), op.E * 9)
            e = np.tile(np.repeat(np.arange(op.E), 9), op.N)
            L.blk[f] = op.role[atom] * op.E + e
    return L


def twin_S(c, Ob, rng):
    a = Ob @ c
    return Ob.T @ (a * rng.choice([-1.0, 1.0], size=a.size))


def twin_R2(c, Ob, blk, rng):
    cp = Ob.T @ (Ob @ c)
    cr = Ob.T @ rng.normal(size=Ob.shape[0])
    out = np.zeros_like(cr)
    for b in np.unique(blk):
        m = blk == b
        wp, wr = float(cp[m] @ cp[m]), float(cr[m] @ cr[m])
        if wp > 1e-18 and wr > 1e-18:
            out[m] = cr[m] * np.sqrt(wp / wr)
    return out


def make_twins(L, real_list, ctype, rng):
    """One control fingerprint per orbital with its symmetry copies (list aligned with L.orbs)."""
    if ctype == "C1":
        return twins(L, rng)
    out = []
    for g, o in enumerate(L.orbs):
        Ob = L.orb_cache[o["ck"]]
        c = real_list[g][0]
        c2 = twin_S(c, Ob, rng) if ctype == "S" else twin_R2(c, Ob, L.blk[o["family"]], rng)
        c2 = c2 / max(np.linalg.norm(c2), 1e-300)
        out.append(np.stack([T @ c2 for T in L.Tm[o["family"]]]))
    return out


# ============================================================
# Core: targets x configurations x (real, controls)
# ============================================================

def core(L, real_list, ctrl_lists, kmax, configs):
    """configs: list of (name, keep_fn(fam, system, tm) -> list of global orbital indices).
    Returns a wide DataFrame: one row per (target orbital, config, k) with columns real and one per control type."""
    rows = []
    for fam, idx in L.fams.items():
        nops = L.nops[fam]
        pos = {g: n for n, g in enumerate(idx)}
        atoms_real = np.concatenate([real_list[g] for g in idx])
        atoms_c = {ct: [np.concatenate([d[g] for g in idx]) for d in draws] for ct, draws in ctrl_lists.items()}
        for s in sorted({L.orbs[g]["system"] for g in idx}):
            W = L.Wh[s]
            Ur = _unit_rows(atoms_real @ W)
            Uc = {ct: [_unit_rows(a @ W) for a in lst] for ct, lst in atoms_c.items()}
            targets = [g for g in idx if L.orbs[g]["system"] == s]
            tm = L.orbs[targets[0]]["tm"]
            for name, keep_fn in configs:
                keep = keep_fn(fam, s, tm)
                if not keep:
                    continue
                rowsel = np.array([pos[g] * nops + c for g in keep for c in range(nops)])
                Ur_s = Ur[rowsel]
                Uc_s = {ct: [u[rowsel] for u in lst] for ct, lst in Uc.items()}
                for g in targets:
                    t = real_list[g][0] @ W
                    t = t / np.linalg.norm(t)
                    real = omp(t, Ur_s, kmax)
                    ctl = {ct: np.array([omp(t, u, kmax) for u in lst]).mean(0) for ct, lst in Uc_s.items()}
                    for k in range(kmax):
                        r = dict(family=fam, system=s, tm=tm, hal=L.orbs[g]["hal"], key=L.orbs[g]["key"], mode=name, k=k + 1,
                                 real=real[k])
                        for ct in ctl:
                            r[ct] = float(ctl[ct][k])
                        rows.append(r)
    return pd.DataFrame(rows)


def main_configs():
    return [(m, (lambda fam, s, tm, m=m: mode_index(L_GLOBAL[0], fam, s, m))) for m in MODES]


L_GLOBAL = [None]


def growth_configs(L, seed, reps, sizes_metals=(1, 2, 3, 4), sizes_orbs=(4, 8, 16, 32)):
    cfgs = []
    all_tm = sorted({o["tm"] for o in L.orbs})
    for m in sizes_metals:
        for rep in range(reps):
            def keep(fam, s, tm, m=m, rep=rep):
                others = [x for x in all_tm if x != tm]
                r = np.random.default_rng([seed, 11, m, rep, sum(map(ord, tm))])
                pick = set(r.choice(others, size=min(m, len(others)), replace=False))
                return [g for g in L.fams[fam] if L.orbs[g]["tm"] in pick]
            cfgs.append((f"metals{m}_r{rep}", keep))
    for n in sizes_orbs:
        for rep in range(reps):
            def keep(fam, s, tm, n=n, rep=rep):
                pool = [g for g in L.fams[fam] if L.orbs[g]["tm"] != tm]
                r = np.random.default_rng([seed, 23, n, rep, sum(map(ord, s))])
                return list(r.choice(pool, size=min(n, len(pool)), replace=False))
            cfgs.append((f"orbs{n}_r{rep}", keep))
    return cfgs


# ============================================================
# Analysis
# ============================================================

def analyse(L, real_list, n_control, kmax, n_boot, rng, n_growth_draws=3, reps=5, motif_draws=3, quiet=True):
    class_cache(L)
    L_GLOBAL[0] = L
    seed = int(rng.integers(1 << 30))
    ctrl = {ct: [make_twins(L, real_list, ct, rng) for _ in range(n_control)] for ct in CTYPES}
    main = core(L, real_list, ctrl, kmax, main_configs())
    gates, verd = {}, {}
    for ct in CTYPES:
        sub = main.rename(columns={ct: "control"})
        sub["diff"] = sub.real - sub.control
        gates[ct] = gate_rows(sub, rng, n_boot)
        gates[ct]["ctype"] = ct
        verd[ct] = overall(gates[ct])
    sR, sS = SCORE[verd["R2"]], SCORE[verd["S"]]
    if sR == 2 and sS == 2:
        final = "SURVIVES"
    elif sR == 2:
        final = "WEIGHT-ONLY"
    elif min(sR, sS) >= 1 or sS == 2:
        final = "PARTIAL"
    else:
        final = "FAILS"
    gctrl = {ct: lst[:n_growth_draws] for ct, lst in ctrl.items() if ct in ("R2", "S")}
    growth = core(L, real_list, gctrl, 3, growth_configs(L, seed, reps))
    mot_rows = []
    for fam in L.fams:
        st, _, _ = motif_stats(L, fam, overlap_matrix(L, fam, real_list))
        st["source"] = "real"
        mot_rows.append(st)
        for ct in CTYPES:
            for d in range(motif_draws):
                st, _, _ = motif_stats(L, fam, overlap_matrix(L, fam, ctrl[ct][d]))
                st["source"] = ct
                mot_rows.append(st)
    return dict(main=main, gates=gates, verdicts=verd, final=final, growth=growth, motifs=pd.DataFrame(mot_rows))


def growth_table(growth, rng, n_boot=500):
    g = growth.copy()
    g["kind"] = g["mode"].str.extract(r"^(metals|orbs)")[0]
    g["size"] = g["mode"].str.extract(r"^(?:metals|orbs)(\d+)_")[0].astype(int)
    rows = []
    for (fam, kind, size, k), d in g.groupby(["family", "kind", "size", "k"]):
        if k not in (1, 3):
            continue
        r = dict(family=fam, kind=kind, size=size, k=k, real=d.real.mean())
        for ct in ("R2", "S"):
            r[ct] = d[ct].mean()
        _, lo, hi, _, _ = metal_boot(d, "real", rng, n_boot)
        r["real_lo"], r["real_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================
# Figures
# ============================================================

def figures(L, main, growth_df, out_dir, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
    fams = sorted(L.fams)
    sty = {"real": ("#0072B2", "-", "o", "real library"), "C1": ("0.5", ":", "v", "C1 random in class"),
           "R2": ("#D55E00", "--", "s", "R2 weight-matched random"), "S": ("#009E73", "-.", "^", "S sign-scrambled real")}
    fig, axes = plt.subplots(1, len(fams), figsize=(4.0 * len(fams), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, fams):
        g = main[(main.family == f) & (main["mode"] == PRIMARY_MODE)]
        for src, (c, ls, mk, lab) in sty.items():
            m = g.groupby("k")[src].mean()
            ax.plot(m.index, m.values, ls=ls, color=c, marker=mk, ms=4, lw=1.4, label=lab)
        ax.axvline(PRIMARY_K, color="0.6", lw=0.7, ls=":")
        ax.set_title(f)
        ax.set_xlabel("fingerprints combined (k), library = other metals")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("overlap with the true orbital")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(out_dir / "stage9b_curves.png", bbox_inches="tight")
    plt.close(fig)

    t = growth_df[growth_df.k == PRIMARY_K]
    fig, axes = plt.subplots(len(fams), 2, figsize=(7.6, 3.2 * len(fams)), sharey=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(fams):
        for j, (kind, xl) in enumerate([("metals", "number of other metals in the library"),
                                        ("orbs", "number of library orbitals")]):
            ax = axes[i, j]
            d = t[(t.family == f) & (t.kind == kind)].sort_values("size")
            ax.plot(d["size"], d.real, "-o", color="#0072B2", ms=4, label="real library")
            ax.fill_between(d["size"], d.real_lo, d.real_hi, color="#0072B2", alpha=0.18, lw=0)
            ax.plot(d["size"], d.R2, "--s", color="#D55E00", ms=4, label="R2 weight-matched random")
            ax.plot(d["size"], d.S, "-.^", color="#009E73", ms=4, label="S sign-scrambled real")
            if kind == "orbs":
                ax.set_xscale("log")
                ax.set_xticks(list(d["size"]), [str(x) for x in d["size"]])
            else:
                ax.set_xticks(list(d["size"]))
            ax.set_xlabel(xl)
            ax.set_title(f, fontsize=9)
            ax.set_ylim(0, 1.02)
        axes[i, 0].set_ylabel("overlap at k = 3")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "stage9b_growth.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Run and report
# ============================================================

def report(L, A, out_dir, n_control, rng, quiet=False, elapsed=0.0):
    lines = []

    def say(s=""):
        lines.append(s)
        if not quiet:
            print(s, flush=True)

    main, gates, verd, final = A["main"], A["gates"], A["verdicts"], A["final"]
    say("=" * 100)
    say("RECURRENCE REPORT  --  real library against controls built from the real orbitals")
    say("=" * 100)
    say("systems " + str(len({o["system"] for o in L.orbs})) + "   families " + ", ".join(
        f"{f} ({len(L.fams[f])} orbitals)" for f in sorted(L.fams)) + f"   control draws per type: {n_control}")
    say("controls  C1 random in class   R2 random with the real weight on metal / halogen atoms at every exponent   "
        "S the real orbital with random signs (magnitudes kept)")
    say()
    say(f"PRIMARY TEST  library = other metals, k = {PRIMARY_K}, difference of mean overlap (real - control)")
    say(f"  SUPPORTED needs difference >= {MARGIN:.2f}, CI lower bound > 0 (resampling the 6 metals), >= {N_METALS_POS} of 6 metals positive, in both families")
    say(f"  {'control':<8}{'family':<8}{'real':>7}{'control':>9}{'diff':>8}{'CI':>18}{'metals+':>9}{'real>=0.8':>11}{'ctrl>=0.8':>11}  verdict")
    for ct in CTYPES:
        for _, r in gates[ct].iterrows():
            say(f"  {ct:<8}{r.family:<8}{r.real:>7.3f}{r.control:>9.3f}{r['diff']:>+8.3f}{f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]':>18}"
                f"{int(r.metals_positive):>6}/{int(r.n_metals)}{r.share_real_ge_0p8:>11.2f}{r.share_control_ge_0p8:>11.2f}  {r.verdict}")
        say(f"  {ct:<8}overall {verd[ct]}")
    say()
    say(f"  FINAL VERDICT: {final}")
    say("    SURVIVES = SUPPORTED against R2 and S;  WEIGHT-ONLY = against R2 but not S (recurrence in where the weight sits, not in the sign pattern);")
    say("    PARTIAL = weaker combinations;  FAILS = neither.")

    say()
    say("OVERLAP BY NUMBER OF COMBINED FINGERPRINTS  (library = other metals; mean over targets; real / C1 / R2 / S)")
    for fam in sorted(L.fams):
        g = main[(main.family == fam) & (main["mode"] == PRIMARY_MODE)]
        say(f"  {fam}")
        say(f"    {'k':<4}{'real':>8}{'C1':>8}{'R2':>8}{'S':>8}")
        for k in KS:
            gk = g[g.k == k]
            if gk.empty:
                continue
            say(f"    {k:<4}{gk.real.mean():>8.2f}{gk.C1.mean():>8.2f}{gk.R2.mean():>8.2f}{gk.S.mean():>8.2f}")
    say()
    say("HOW OFTEN A NEAR-IDENTICAL FINGERPRINT EXISTS ELSEWHERE  (k = 1, library = other metals): share of orbitals with overlap >= 0.8")
    say(f"  {'family':<8}{'real':>7}{'C1':>7}{'R2':>7}{'S':>7}")
    for fam in sorted(L.fams):
        g = main[(main.family == fam) & (main["mode"] == PRIMARY_MODE) & (main.k == 1)]
        say(f"  {fam:<8}{(g.real >= 0.8).mean():>7.2f}{(g.C1 >= 0.8).mean():>7.2f}{(g.R2 >= 0.8).mean():>7.2f}{(g.S >= 0.8).mean():>7.2f}")

    say()
    say("LIBRARY SIZE  overlap at k = 3 for libraries of different size (mean over targets and random draws; real [95 % CI over metals] / R2 / S)")
    gt = A["growth_table"]
    for fam in sorted(L.fams):
        for kind, lab in (("metals", "number of other metals"), ("orbs", "number of library orbitals")):
            d = gt[(gt.family == fam) & (gt.kind == kind) & (gt.k == PRIMARY_K)].sort_values("size")
            say(f"  {fam}  by {lab}")
            say(f"    {'size':<6}{'real':>8}{'CI':>18}{'R2':>8}{'S':>8}")
            for _, r in d.iterrows():
                say(f"    {int(r['size']):<6}{r.real:>8.2f}{f'[{r.real_lo:.2f}, {r.real_hi:.2f}]':>18}{r.R2:>8.2f}{r.S:>8.2f}")

    say()
    say("MOTIF ATLAS  clusters at mean overlap >= 0.6; SHARED = orbitals of >= 3 metals  (controls: mean over twin draws)")
    mot = A["motifs"]
    say(f"  {'family':<8}{'source':<8}{'clusters':>9}{'singletons':>11}{'shared motifs':>14}{'orbitals in shared':>20}")
    for fam in sorted(L.fams):
        for src in ("real",) + CTYPES:
            d = mot[(mot.family == fam) & (mot.source == src)]
            say(f"  {fam:<8}{src:<8}{d.n_clusters.mean():>9.1f}{d.n_singletons.mean():>11.1f}{d.n_shared_motifs.mean():>14.1f}"
                f"{d.share_in_shared.mean():>20.2f}")
    say()
    say("HOW TO READ THIS")
    say("  * S is the hardest control: it keeps where every orbital puts its weight and destroys only the signs.  Beating S means the nodal / bonding")
    say("    pattern, the shape itself, recurs.  If only R2 is beaten, the repertoire is about where weight sits (metal d versus halogen p, which")
    say("    exponents), which is a weaker statement.")
    say("  * Atoms are fitted using the true orbital (oracle): the library can express the orbital.  Choosing the atoms from part of the")
    say("    orbital is tested by orbital_motif_completion.py.")
    say("  * Library-size curves: a real library that is good with 1-2 metals or 4-8 orbitals and pulls away from the controls indicates a small shared")
    say("    repertoire; a gap that appears only at full size would be a size effect.")
    say("  * 36 systems from 6 metals; targets within a metal are not independent (metal-level intervals).  Motif atlas and growth curves are descriptive.")
    say(f"({elapsed:.0f} s)  files written to {out_dir}")
    (Path(out_dir) / "stage9b_report.txt").write_text("\n".join(lines), encoding="utf-8")


def run(code_dir, basis, out_dir, n_control=6, n_boot=2000, sym_tol=0.30, n_points=40000, kmax=8, seed=0, reps=5,
        make_figs=True, quiet=False, lib=None, real_override=None):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    L = lib or build_library(code_dir, basis, sym_tol, n_points, seed, verbose=not quiet)
    class_cache(L)
    real_list = real_override or [o["Xc"] for o in L.orbs]
    rng = np.random.default_rng(seed + 7)
    A = analyse(L, real_list, n_control, kmax, n_boot, rng, reps=reps)
    A["growth_table"] = growth_table(A["growth"], rng)
    A["main"].to_csv(out_dir / "stage9b_main.csv", index=False)
    pd.concat(A["gates"].values()).to_csv(out_dir / "stage9b_gate.csv", index=False)
    A["growth_table"].to_csv(out_dir / "stage9b_growth.csv", index=False)
    A["motifs"].to_csv(out_dir / "stage9b_motifs.csv", index=False)
    report(L, A, out_dir, n_control, rng, quiet=quiet, elapsed=time.time() - t0)
    if make_figs:
        figures(L, A["main"], A["growth_table"], out_dir, rng)
    A["lib"] = L
    return A


# ============================================================
# Self-test
# ============================================================

def selftest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and bool(cond)

    print("SELF-TEST on planted synthetic worlds (mechanism checks only)")
    tmp = Path(tempfile.mkdtemp(prefix="control_selftest_"))

    def lib_for(mode, seed):
        d = tmp / f"{mode}{seed}"
        d.mkdir()
        make_world(d, mode, seed)
        return build_library(d, "medium", n_points=6000, seed=seed, verbose=False)

    print("\n[1] class decomposition and the control constructors")
    L = lib_for("shared", 1)
    class_cache(L)
    rng = np.random.default_rng(0)
    worst_orth, worst_proj, worst_rank = 0.0, 0.0, 0
    for ck, Ob in L.orb_cache.items():
        P = class_projector(L, ck)
        worst_orth = max(worst_orth, float(np.abs(Ob @ Ob.T - np.eye(len(Ob))).max()))
        worst_proj = max(worst_proj, float(np.abs(Ob.T @ Ob - P).max()))
        worst_rank = max(worst_rank, abs(len(Ob) - round(float(np.trace(P)))))
    check(worst_orth < 1e-8 and worst_proj < 1e-8 and worst_rank == 0,
          f"orbit basis orthonormal ({worst_orth:.1e}), reproduces the class projector ({worst_proj:.1e}), orbit count = trace ({worst_rank})")
    bad_cls = bad_mag = bad_blk = 0.0
    for g in range(0, len(L.orbs), 5):
        o = L.orbs[g]
        Ob, blk = L.orb_cache[o["ck"]], L.blk[o["family"]]
        P = Ob.T @ Ob
        c = o["Xc"][0]
        cs, cr = twin_S(c, Ob, rng), twin_R2(c, Ob, blk, rng)
        bad_cls = max(bad_cls, float(np.linalg.norm(P @ cs - cs)), float(np.linalg.norm(P @ cr - cr)))
        bad_mag = max(bad_mag, float(np.abs(np.abs(Ob @ cs) - np.abs(Ob @ c)).max()))
        cp = P @ c
        bad_blk = max(bad_blk, max(abs(float(cr[blk == b] @ cr[blk == b]) - float(cp[blk == b] @ cp[blk == b]))
                                   for b in np.unique(blk)))
    check(bad_cls < 1e-8, f"S and R2 controls stay inside the symmetry class ({bad_cls:.1e})")
    check(bad_mag < 1e-10, f"S keeps every magnitude ({bad_mag:.1e})")
    check(bad_blk < 1e-8, f"R2 reproduces the weight on each (role x exponent) block ({bad_blk:.1e})")

    def go(L_, real_list=None, nc=3, reps=3, seed=1):
        class_cache(L_)
        rl = real_list or [o["Xc"] for o in L_.orbs]
        rg = np.random.default_rng(seed)
        A = analyse(L_, rl, nc, 8, 400, rg, n_growth_draws=2, reps=reps, motif_draws=2)
        A["growth_table"] = growth_table(A["growth"], rg, 200)
        return A

    def show(A):
        for ct in CTYPES:
            print(f"   vs {ct}:", A["verdicts"][ct], " diff", np.round(A["gates"][ct]["diff"].values, 3))

    print("\n[2] shared world: every system holds the same orbitals (must SURVIVE; the sign scramble must destroy the match)")
    A = go(L)
    show(A)
    check(A["final"] == "SURVIVES", f"final verdict {A['final']}")
    g1 = A["main"][(A["main"]["mode"] == PRIMARY_MODE) & (A["main"].k == 1)]
    check(g1.real.mean() > 0.9 and g1.S.mean() < 0.7, f"k=1: real {g1.real.mean():.3f}, S {g1.S.mean():.3f}, R2 {g1.R2.mean():.3f}")
    gt = A["growth_table"]
    r1 = gt[(gt.kind == "metals") & (gt["size"] == 1) & (gt.k == 3)].real.mean()
    check(r1 > 0.9, f"even ONE other metal gives overlap {r1:.3f} at k=3 (a small shared repertoire)")

    print("\n[3] magnitude-only world: same weights everywhere, independent random signs (must NOT beat S)")
    rg = np.random.default_rng(3)
    scr = []
    for o in L.orbs:   # ONE scramble per orbital; its symmetry copies are then generated from that single vector
        c = twin_S(o["Xc"][0], L.orb_cache[o["ck"]], rg)
        c = c / np.linalg.norm(c)
        scr.append(np.stack([T @ c for T in L.Tm[o["family"]]]))
    A3 = go(L, real_list=scr)
    show(A3)
    check(A3["verdicts"]["S"] == "NONE" and A3["final"] in ("FAILS", "WEIGHT-ONLY"),
          f"verdict vs S = {A3['verdicts']['S']}, final {A3['final']}")

    print("\n[4] independent world: fresh random orbitals per system (must FAIL against every control)")
    L2 = lib_for("independent", 2)
    A4 = go(L2, seed=2)
    show(A4)
    check(A4["final"] == "FAILS" and all(v == "NONE" for v in A4["verdicts"].values()), f"final {A4['final']}")
    dd = max(abs(x) for ct in CTYPES for x in A4["gates"][ct]["diff"])
    check(dd < 0.10, f"largest |difference| against any control = {dd:.3f}")

    print("\n[5] mixture world: each orbital = 3 of 8 shared motifs (must SURVIVE)")
    L3 = lib_for("mixture", 5)
    A5 = go(L3, seed=5)
    show(A5)
    check(A5["final"] == "SURVIVES", f"final {A5['final']}")

    print("\n[6] leakage: scrambling the target's own metal's other systems cannot change an 'other metals' result")
    class_cache(L)
    cfg = [("other_metal", lambda fam, s, tm: mode_index(L, fam, s, "other_metal"))]
    rl = [o["Xc"] for o in L.orbs]
    ctl = {"R2": [make_twins(L, rl, "R2", np.random.default_rng(4))]}
    base = core(L, rl, ctl, 3, cfg)
    rl2 = [x.copy() for x in rl]
    rs = np.random.default_rng(9)
    for i, o in enumerate(L.orbs):
        if o["tm"] == "Fe" and o["system"] != "Fe4Cl9":
            rl2[i] = rs.normal(size=rl2[i].shape)
    ctl2 = {"R2": [[x if (L.orbs[i]["tm"] != "Fe" or L.orbs[i]["system"] == "Fe4Cl9") else make_twins(L, rl2, "R2", np.random.default_rng(4))[i]
                    for i, x in enumerate(ctl["R2"][0])]]}
    alt = core(L, rl2, ctl2, 3, cfg)
    a = base[base.system == "Fe4Cl9"].real.to_numpy()
    b = alt[alt.system == "Fe4Cl9"].real.to_numpy()
    check(len(a) > 0 and np.allclose(a, b), f"max change {np.abs(a - b).max():.2e}")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage9b_output")
    ap.add_argument("--n-control", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_control, a.n_boot, a.sym_tol, a.n_points, a.kmax, a.seed, a.reps, not a.no_figures)


if __name__ == "__main__":
    main()
