#!/usr/bin/env python3
"""
Completion of a held-out orbital from a partial observation.

Only part of the held-out orbital is shown; the vocabulary entries and their weights are chosen
from that part alone, and the whole orbital is rebuilt.

Observations
    metal_atoms     coefficients on the metal atoms only
    halogen_atoms   coefficients on the halogen atoms only
    random_atoms    coefficients on a fixed random quarter of the atoms
    atom_weights    one number per atom (its total weight); no signs, no shape
    all_atoms       everything (the ceiling)

Method  vocabulary = K = 16 medoid orbitals chosen on the five other metals, with all their lattice
    copies.  For coefficient observations k = 3 entries are chosen greedily and combined by least
    squares on the observed coordinates; for atom_weights the entry with the best-matching weight
    pattern is taken (k = 1).  Scored against the true full orbital in the real-space metric.

Comparisons  floor (the observed part with zeros elsewhere), vocabularies chosen on sign-scrambled
    (S) and on weight-matched random (R2) copies of the training orbitals.

Test (fixed in advance; per observation, leave-one-metal-out)  the completion must beat every
    comparison by >= 0.05 with CI lower bound > 0 and >= 4 of 6 metals positive, in both families.

Output   stage12_results.csv, stage12_report.txt, stage12_completion.png

Usage    python orbital_motif_completion.py --selftest
         python orbital_motif_completion.py --codes orbital_code_output --basis medium --output stage12_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from orbital_motif_ablation import VARIANTS, sim_matrix
from orbital_motif_control import class_cache, make_twins
from orbital_motif_dictionary import M_COMP, N_POS_COMP, _gate, kmedoids, plant
from orbital_motif_library import _unit_rows, build_library, make_world, overall

K_DICT, K_COEF, K_WEIGHT = 16, 3, 1
OBS_COEF = ("metal_atoms", "halogen_atoms", "random_atoms", "all_atoms")
OBS_ALL = OBS_COEF + ("atom_weights",)
CTRL = ("S", "R2")
SUPP = "SUPPORTED"


def layout(L, fam):
    op = L.opers[fam]
    E9 = op.E * 9
    atom = np.repeat(np.arange(op.N), E9)
    return op, atom, E9


def masks(L, fam, seed=0):
    op, atom, _ = layout(L, fam)
    rng = np.random.default_rng(seed)
    pick = rng.choice(op.N, max(1, op.N // 4), replace=False)
    return {"metal_atoms": np.flatnonzero(op.role[atom] == 0), "halogen_atoms": np.flatnonzero(op.role[atom] != 0),
            "random_atoms": np.flatnonzero(np.isin(atom, pick)), "all_atoms": np.arange(len(atom))}


def _ov(a, b, W):
    a, b = a @ W, b @ W
    return abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)


def complete(L, fam, atoms, targets, xreal, S, kmax):
    """Atoms and weights chosen from the observed coordinates S of each target only.  Returns (overlaps (n, kmax), floor (n,), recon list)."""
    cp = np.stack([T @ a for a in atoms for T in L.Tm[fam]])
    U = _unit_rows(cp[:, S])
    res, floor, recs = [], [], []
    for g in targets:
        W = L.Wh[L.orbs[g]["system"]]
        t = xreal[g][0]
        ts = t[S]
        u = ts / np.linalg.norm(ts)
        r, sel, row, rr = u.copy(), [], [], []
        for _ in range(kmax):
            c = np.abs(U @ r)
            if sel:
                c[sel] = -1.0
            sel.append(int(np.argmax(c)))
            coef, *_ = np.linalg.lstsq(cp[sel][:, S].T, ts, rcond=None)
            r = u - (cp[sel][:, S].T @ coef) / np.linalg.norm(ts)
            rec = cp[sel].T @ coef
            rr.append(rec)
            row.append(_ov(rec, t, W))
        z = np.zeros_like(t)
        z[S] = ts
        res.append(row)
        floor.append(_ov(z, t, W))
        recs.append(rr)
    return np.array(res), np.array(floor), recs


def retrieve_by_weights(L, fam, atoms, targets, xreal):
    """One number per atom (total weight) is all that is shown; the best-matching atom copy is the prediction."""
    op, atom, E9 = layout(L, fam)
    cp = np.stack([T @ a for a in atoms for T in L.Tm[fam]])
    wc = _unit_rows(np.sqrt(np.stack([np.bincount(atom, weights=v * v, minlength=op.N) for v in cp])))
    out = []
    for g in targets:
        t = xreal[g][0]
        wt = np.sqrt(np.bincount(atom, weights=t * t, minlength=op.N))
        wt = wt / np.linalg.norm(wt)
        out.append(_ov(cp[int(np.argmax(wc @ wt))], t, L.Wh[L.orbs[g]["system"]]))
    return np.array(out)


def analyse(L, n_control, n_boot, rng, verbose=False, k_dict=K_DICT):
    class_cache(L)
    real_x = [o["Xc"] for o in L.orbs]
    rows = []
    for fam, idx in L.fams.items():
        pos = {g: n for n, g in enumerate(idx)}
        full = VARIANTS["full"]
        M_real = sim_matrix(L, fam, real_x, full)
        ctl_x = {ct: [make_twins(L, real_x, ct, rng) for _ in range(n_control)] for ct in CTRL}
        ctl_M = {ct: [sim_matrix(L, fam, tw, full) for tw in ctl_x[ct]] for ct in CTRL}
        mk = masks(L, fam)
        for tm in sorted({L.orbs[g]["tm"] for g in idx}):
            t0 = time.time()
            train = [g for g in idx if L.orbs[g]["tm"] != tm]
            targets = [g for g in idx if L.orbs[g]["tm"] == tm]
            ptr = [pos[g] for g in train]
            sub = lambda M: M[np.ix_(ptr, ptr)]
            atoms = {"real": np.stack([real_x[train[m]][0] for m in kmedoids(sub(M_real), k_dict)])}
            for ct in CTRL:
                atoms[ct] = [np.stack([tw[train[m]][0] for m in kmedoids(sub(Mc), k_dict)]) for tw, Mc in zip(ctl_x[ct], ctl_M[ct])]
            for ob in OBS_COEF:
                S = mk[ob]
                r, fl, _ = complete(L, fam, atoms["real"], targets, real_x, S, K_COEF)
                cr = {ct: np.mean([complete(L, fam, a, targets, real_x, S, K_COEF)[0] for a in atoms[ct]], 0) for ct in CTRL}
                for j, g in enumerate(targets):
                    o = L.orbs[g]
                    rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], obs=ob, k=K_COEF,
                                     completed=float(r[j, -1]), floor=float(fl[j]), learned_S=float(cr["S"][j, -1]),
                                     learned_R2=float(cr["R2"][j, -1])))
            r = retrieve_by_weights(L, fam, atoms["real"], targets, real_x)
            cr = {ct: np.mean([retrieve_by_weights(L, fam, a, targets, real_x) for a in atoms[ct]], 0) for ct in CTRL}
            for j, g in enumerate(targets):
                o = L.orbs[g]
                rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], obs="atom_weights", k=K_WEIGHT,
                                 completed=float(r[j]), floor=np.nan, learned_S=float(cr["S"][j]), learned_R2=float(cr["R2"][j])))
            if verbose:
                print(f"  {fam} held-out {tm}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    gates, verd = {}, {}
    for ob in OBS_ALL:
        if ob == "all_atoms":
            continue
        d = df[df.obs == ob].copy()
        comps = ["floor", "learned_S", "learned_R2"] if ob != "atom_weights" else ["learned_S", "learned_R2"]
        gates[ob], vs = {}, []
        for c in comps:
            w = d.copy()
            w["a"], w["b"], w["diff"] = w["completed"], w[c], w["completed"] - w[c]
            gates[ob][c] = _gate(w, M_COMP, N_POS_COMP, rng, n_boot)
            vs.append(overall(gates[ob][c]))
        ctrl_vs = [v for c, v in zip(comps, vs) if c != "floor"]
        if all(v == SUPP for v in vs):
            verd[ob] = SUPP
        elif all(v in (SUPP, "PARTIAL") for v in ctrl_vs):
            verd[ob] = "PARTIAL"
        else:
            verd[ob] = "NONE"
    return dict(df=df, gates=gates, verdicts=verd)


def report(A, L, n_control):
    df = A["df"]
    out = []
    P = out.append
    P("=" * 100)
    P("COMPLETION REPORT  --  completing an orbital from a PART of it (leave-one-metal-out)")
    P("=" * 100)
    P(f"systems {len({o['system'] for o in L.orbs})}   dictionary K = {K_DICT} medoid orbitals chosen on five metals   control draws: {n_control}")
    P("Only the observed part of the held-out orbital is used to choose atoms and weights; the score is the overlap of the completed orbital")
    P("with the TRUE full orbital in the real-space metric.  Coefficient observations use k = 3 atoms; atom_weights uses k = 1.")
    P("")
    P("MEAN OVERLAP WITH THE TRUE ORBITAL")
    P(f"  {'observation':<15}{'family':<9}{'completed':>10}{'floor':>8}{'S-trained':>11}{'R2-trained':>12}")
    for ob in OBS_ALL:
        for fam in L.fams:
            d = df[(df.obs == ob) & (df.family == fam)]
            fl = f"{d.floor.mean():8.3f}" if d.floor.notna().any() else f"{'-':>8}"
            P(f"  {ob:<15}{fam:<9}{d.completed.mean():10.3f}{fl}{d.learned_S.mean():11.3f}{d.learned_R2.mean():12.3f}")
    P("  (all_atoms is the ceiling; floor = the observed part with zeros elsewhere)")
    P("")
    P(f"PRE-REGISTERED TESTS  completion must beat each comparison by >= {M_COMP:.2f}, CI lower > 0, >= {N_POS_COMP} of 6 metals positive, in both families")
    for ob, gd in A["gates"].items():
        P(f"  {ob}:  {A['verdicts'][ob]}")
        for c, g in gd.items():
            for _, r in g.iterrows():
                P(f"      vs {c:<11}{r.family:<8} diff {r['diff']:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  metals+ {r.metals_positive}/{r.n_metals}  {r.verdict}")
    P("")
    P("WHAT EACH ANSWER MEANS")
    P("  SUPPORTED   knowing only that part of the orbital is enough to choose the right motif and rebuild the rest.")
    P("  PARTIAL     the part picks a motif better than the controls but does not beat just keeping what was observed (the floor).")
    P("  NONE        that part does not determine the rest.")
    P("  36 systems from 6 metals; the observed part here is the true DFT coefficient.")
    return "\n".join(out)


def figures(A, L, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = A["df"]
    fams = list(L.fams)
    series = [("floor", "#999999", "observed part only"), ("learned_S", "#CC79A7", "S-trained dictionary"),
              ("learned_R2", "#D55E00", "R2-trained dictionary"), ("completed", "#0072B2", "real dictionary")]
    fig, axes = plt.subplots(1, len(fams), figsize=(6.2 * len(fams), 4.0), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        w = 0.2
        for i, (col, c, lab) in enumerate(series):
            vals = [df[(df.family == fam) & (df.obs == ob)][col].mean() for ob in OBS_ALL]
            ax.bar(np.arange(len(OBS_ALL)) + (i - 1.5) * w, vals, w, color=c, label=lab)
        ax.set_xticks(range(len(OBS_ALL)))
        ax.set_xticklabels([o.replace("_", " ") for o in OBS_ALL], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("overlap with the true orbital")
        ax.set_ylim(0, 1)
        ax.set_title(fam)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage12_completion.png", dpi=200)
    plt.close(fig)


def run(code_dir, basis, out_dir, n_control=2, n_boot=2000, sym_tol=0.30, n_points=40000, seed=0, make_figs=True):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = build_library(code_dir, basis, sym_tol=sym_tol, n_points=n_points, seed=seed)
    A = analyse(L, n_control, n_boot, np.random.default_rng(seed), verbose=True)
    A["df"].to_csv(out / "stage12_results.csv", index=False)
    txt = report(A, L, n_control)
    (out / "stage12_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if make_figs:
        figures(A, L, out)
    print(f"({time.time() - t0:.0f} s)  files written to {out}")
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
    tmp = Path(tempfile.mkdtemp(prefix="completion_selftest_"))
    base = tmp / "base"
    base.mkdir()
    make_world(base, "shared", 1)
    mot, rg = {}, np.random.default_rng(7)

    def rnd(o):
        k = (o["system"], o["key"])
        if k not in mot:
            mot[k] = int(rg.integers(3))
        return mot[k]

    def uniq_rule():
        n = {"i": 0}

        def f(o):
            n["i"] += 1
            return n["i"]
        return f

    def world(name, rule, noise, seed, scramble=False):
        L = build_library(base, "medium", n_points=6000, seed=seed, verbose=False)
        class_cache(L)
        plant(L, rule, seed, noise, scramble)
        t0 = time.time()
        A = analyse(L, 1, 300, np.random.default_rng(seed))
        d = A["df"]
        print(f"   [{name}] " + "  ".join(f"{ob}: {d[d.obs == ob].completed.mean():.2f}/S {d[d.obs == ob].learned_S.mean():.2f}"
                                           for ob in OBS_ALL) + f"   ({time.time() - t0:.0f} s)")
        print("      verdicts: " + ", ".join(f"{k}: {v}" for k, v in A["verdicts"].items()))
        return A, L

    print("\n[1] shared motifs (a part must pick the motif and rebuild the rest)")
    A, L = world("shared", rnd, 0.1, 2)
    check(A["verdicts"]["metal_atoms"] == SUPP, f"metal_atoms {A['verdicts']['metal_atoms']}")
    check(A["verdicts"]["atom_weights"] in (SUPP, "PARTIAL"), f"atom_weights {A['verdicts']['atom_weights']}")
    d = A["df"]
    check(d[d.obs == "all_atoms"].completed.mean() >= d[d.obs == "metal_atoms"].completed.mean() - 0.02,
          "all_atoms (the oracle) is at least as good as a part")

    print("\n[2] independent orbitals everywhere (must be NONE for every observation)")
    A, _ = world("independent", uniq_rule(), 0.0, 3)
    check(all(v == "NONE" for v in A["verdicts"].values()), f"verdicts {sorted(set(A['verdicts'].values()))}")

    print("\n[3] magnitude-only world: shared weights, random signs (must NOT beat the S-trained dictionary)")
    A, _ = world("magnitude-only", lambda o: o["key"], 0.0, 4, scramble=True)
    check(all(v != SUPP for v in A["verdicts"].values()), f"verdicts {A['verdicts']}")

    print("\n[4] leakage: nothing outside the observed coordinates may reach the completion")
    L = build_library(base, "medium", n_points=6000, seed=5, verbose=False)
    class_cache(L)
    plant(L, rnd, 5, 0.1)
    fam = next(iter(L.fams))
    idx = L.fams[fam]
    rx = [o["Xc"] for o in L.orbs]
    tgt = [g for g in idx if L.orbs[g]["tm"] == "Fe"][:3]
    S = masks(L, fam)["metal_atoms"]
    atoms = np.stack([rx[g][0] for g in idx if L.orbs[g]["tm"] != "Fe"][:16])
    _, _, rec1 = complete(L, fam, atoms, tgt, rx, S, 3)
    rx2 = list(rx)
    rr = np.random.default_rng(1)
    outside = np.setdiff1d(np.arange(len(rx[0][0])), S)
    for g in tgt:
        x = rx[g].copy()
        x[0][outside] = rr.normal(size=len(outside))
        rx2[g] = x
    _, _, rec2 = complete(L, fam, atoms, tgt, rx2, S, 3)
    same = all(np.allclose(a, b) for r1, r2 in zip(rec1, rec2) for a, b in zip(r1, r2))
    check(same, "completion identical when everything outside the observed part is replaced by noise")
    wt = retrieve_by_weights(L, fam, atoms, tgt, rx)
    check(np.all(wt >= 0) and np.all(wt <= 1 + 1e-9), "atom_weights retrieval scores are valid overlaps")

    print("\n[5] all_atoms (fitted in coefficient space) is close to the real-space-metric coding")
    from orbital_motif_ablation import code_variant
    a_oracle = code_variant(L, fam, atoms, tgt, rx, 3, VARIANTS["full"])[:, -1]
    r, _, _ = complete(L, fam, atoms, tgt, rx, masks(L, fam)["all_atoms"], 3)
    check(np.abs(a_oracle - r[:, -1]).max() < 0.02, f"max difference {np.abs(a_oracle - r[:, -1]).max():.1e}")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage12_output")
    ap.add_argument("--n-control", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_control, a.n_boot, a.sym_tol, a.n_points, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
