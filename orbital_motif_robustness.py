#!/usr/bin/env python3
"""
Robustness of orbital completion to errors in the observed part.

The observed part of the held-out orbital is perturbed and the completion is repeated with the
same comparisons as orbital_motif_completion.py.  The same perturbed observation is given to the
real vocabulary and to the controls.

Perturbations (sigma = relative size of the error)
    additive   Gaussian noise of standard deviation sigma x (RMS of the observed part)
    block      each (atom role x exponent) block multiplied by exp(sigma x N(0,1)); signs kept
    weights    (atom_weights) every atom weight multiplied by exp(sigma x N(0,1))
    sigma = 0, 0.1, 0.25, 0.5, 1.0

Test (fixed in advance)  at each sigma the completion must beat the floor, the S-trained and the
    R2-trained vocabularies by >= 0.05, CI lower bound > 0, >= 4 of 6 metals positive, in both
    families.  Tolerance sigma* = the largest sigma at which this holds there and at every smaller
    sigma.  ROBUST sigma* >= 0.25, MODERATE sigma* = 0.1, FRAGILE sigma* < 0.1.

Output   stage12b_results.csv, stage12b_report.txt, stage12b_robustness.png

Usage    python orbital_motif_robustness.py --selftest
         python orbital_motif_robustness.py --codes orbital_code_output --basis medium --output stage12b_output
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
from orbital_motif_completion import K_COEF, K_WEIGHT, _ov, layout, masks
from orbital_motif_control import class_cache, make_twins
from orbital_motif_dictionary import M_COMP, N_POS_COMP, _gate, kmedoids, plant
from orbital_motif_library import _unit_rows, build_library, make_world, overall

SIGMAS = (0.0, 0.1, 0.25, 0.5, 1.0)
KINDS = {"metal_atoms": ("additive", "block"), "halogen_atoms": ("additive", "block"), "atom_weights": ("weights",)}
CTRL = ("S", "R2")
K_DICT = 16
SUPP = "SUPPORTED"


def perturb(kind, sigma, ts, blk, rng):
    if sigma == 0:
        return ts.copy()
    if kind == "additive":
        return ts + sigma * np.linalg.norm(ts) / np.sqrt(len(ts)) * rng.normal(size=len(ts))
    ub = np.unique(blk)
    f = np.exp(sigma * rng.normal(size=len(ub)))
    return ts * f[np.searchsorted(ub, blk)]


def complete_from(L, fam, atoms, targets, xreal, S, kmax, ts_list):
    """Completion as in orbital_motif_completion.complete, with the observed vector of each target given (ts_list[j])."""
    cp = np.stack([T @ a for a in atoms for T in L.Tm[fam]])
    U = _unit_rows(cp[:, S])
    res, floor = [], []
    for j, g in enumerate(targets):
        W = L.Wh[L.orbs[g]["system"]]
        t = xreal[g][0]
        ts = ts_list[j]
        u = ts / np.linalg.norm(ts)
        r, sel = u.copy(), []
        for _ in range(kmax):
            c = np.abs(U @ r)
            if sel:
                c[sel] = -1.0
            sel.append(int(np.argmax(c)))
            coef, *_ = np.linalg.lstsq(cp[sel][:, S].T, ts, rcond=None)
            r = u - (cp[sel][:, S].T @ coef) / np.linalg.norm(ts)
        res.append(_ov(cp[sel].T @ coef, t, W))
        z = np.zeros_like(t)
        z[S] = ts
        floor.append(_ov(z, t, W))
    return np.array(res), np.array(floor)


def retrieve_from(L, fam, atoms, targets, xreal, wt_list):
    op, atom, _ = layout(L, fam)
    cp = np.stack([T @ a for a in atoms for T in L.Tm[fam]])
    wc = _unit_rows(np.sqrt(np.stack([np.bincount(atom, weights=v * v, minlength=op.N) for v in cp])))
    out = []
    for j, g in enumerate(targets):
        wt = wt_list[j] / np.linalg.norm(wt_list[j])
        out.append(_ov(cp[int(np.argmax(wc @ wt))], xreal[g][0], L.Wh[L.orbs[g]["system"]]))
    return np.array(out)


def analyse(L, n_control, draws, n_boot, rng, sigmas=SIGMAS, verbose=False, k_dict=K_DICT):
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
        op, atom, _ = layout(L, fam)
        for tm in sorted({L.orbs[g]["tm"] for g in idx}):
            t0 = time.time()
            train = [g for g in idx if L.orbs[g]["tm"] != tm]
            targets = [g for g in idx if L.orbs[g]["tm"] == tm]
            ptr = [pos[g] for g in train]
            sub = lambda M: M[np.ix_(ptr, ptr)]
            atoms = {"real": np.stack([real_x[train[m]][0] for m in kmedoids(sub(M_real), k_dict)])}
            for ct in CTRL:
                atoms[ct] = [np.stack([tw[train[m]][0] for m in kmedoids(sub(Mc), k_dict)]) for tw, Mc in zip(ctl_x[ct], ctl_M[ct])]
            for ob, kinds in KINDS.items():
                for kind in kinds:
                    for sg in sigmas:
                        nd = 1 if sg == 0 else draws
                        acc = {c: [] for c in ("completed", "floor", "learned_S", "learned_R2")}
                        for d in range(nd):
                            seed = 1000 * d + 17
                            if ob == "atom_weights":
                                wl = []
                                for g in targets:
                                    t = real_x[g][0]
                                    w = np.sqrt(np.bincount(atom, weights=t * t, minlength=op.N))
                                    r_ = np.random.default_rng(seed + 31 * g)
                                    wl.append(w * np.exp(sg * r_.normal(size=len(w))) if sg > 0 else w)
                                acc["completed"].append(retrieve_from(L, fam, atoms["real"], targets, real_x, wl))
                                acc["floor"].append(np.full(len(targets), np.nan))
                                for ct in CTRL:
                                    acc[f"learned_{ct}"].append(np.mean([retrieve_from(L, fam, a, targets, real_x, wl) for a in atoms[ct]], 0))
                            else:
                                S = mk[ob]
                                blk = L.blk[fam][S]
                                tl = [perturb(kind, sg, real_x[g][0][S], blk, np.random.default_rng(seed + 31 * g)) for g in targets]
                                r, fl = complete_from(L, fam, atoms["real"], targets, real_x, S, K_COEF, tl)
                                acc["completed"].append(r)
                                acc["floor"].append(fl)
                                for ct in CTRL:
                                    acc[f"learned_{ct}"].append(np.mean([complete_from(L, fam, a, targets, real_x, S, K_COEF, tl)[0]
                                                                         for a in atoms[ct]], 0))
                        m = {c: np.mean(v, 0) for c, v in acc.items()}
                        for j, g in enumerate(targets):
                            o = L.orbs[g]
                            rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], obs=ob, kind=kind,
                                             sigma=sg, completed=float(m["completed"][j]), floor=float(m["floor"][j]),
                                             learned_S=float(m["learned_S"][j]), learned_R2=float(m["learned_R2"][j])))
            if verbose:
                print(f"  {fam} held-out {tm}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    tol = {}
    gates = {}
    for ob, kinds in KINDS.items():
        for kind in kinds:
            ok_so_far, star = True, None
            for sg in sigmas:
                d = df[(df.obs == ob) & (df.kind == kind) & (df.sigma == sg)]
                comps = ["floor", "learned_S", "learned_R2"] if ob != "atom_weights" else ["learned_S", "learned_R2"]
                vs = []
                for c in comps:
                    w = d.copy()
                    w["a"], w["b"], w["diff"] = w["completed"], w[c], w["completed"] - w[c]
                    g = _gate(w, M_COMP, N_POS_COMP, rng, n_boot)
                    gates[(ob, kind, sg, c)] = g
                    vs.append(overall(g))
                if ok_so_far and all(v == SUPP for v in vs):
                    star = sg
                else:
                    ok_so_far = False
            tol[(ob, kind)] = star
    verd = {}
    for k_, s_ in tol.items():
        verd[k_] = "FRAGILE" if (s_ is None or s_ < 0.1) else "MODERATE" if s_ < 0.25 else "ROBUST"
    return dict(df=df, tol=tol, verdicts=verd, gates=gates)


def report(A, L, n_control, draws):
    df = A["df"]
    out = []
    P = out.append
    P("=" * 100)
    P("ROBUSTNESS REPORT  --  how much error in the observed part can the completion tolerate?")
    P("=" * 100)
    P(f"systems {len({o['system'] for o in L.orbs})}   K = {K_DICT} medoids chosen on five metals   noise draws per case: {draws}   control draws: {n_control}")
    P("The same perturbed observation is given to the real dictionary and to the controls.  sigma = relative size of the error (1 = as large as the signal).")
    P("")
    sg = sorted(df.sigma.unique())
    for (ob, kind), v in A["verdicts"].items():
        star = A["tol"][(ob, kind)]
        P(f"{ob}  /  {kind}   tolerance sigma* = {'none' if star is None else star}   ->  {v}")
        P(f"  {'':<22}" + "".join(f"{f'sigma={s}':>12}" for s in sg))
        for fam in L.fams:
            for col, lab in (("completed", "completed"), ("floor", "floor"), ("learned_S", "S-trained"), ("learned_R2", "R2-trained")):
                if col == "floor" and ob == "atom_weights":
                    continue
                vals = [df[(df.obs == ob) & (df.kind == kind) & (df.family == fam) & (df.sigma == s)][col].mean() for s in sg]
                P(f"  {fam + ' ' + lab:<22}" + "".join(f"{x:12.3f}" for x in vals))
        P("")
    P("TOLERANCE  = the largest sigma at which the completion still beats the floor, the S-trained and the R2-trained dictionaries by >= "
      f"{M_COMP:.2f} (CI lower > 0, >= {N_POS_COMP} of 6 metals, both families), at that and at every smaller sigma.")
    P("VERDICT    ROBUST sigma* >= 0.25;  MODERATE sigma* = 0.1;  FRAGILE sigma* < 0.1.")
    P("")
    P("HOW TO READ THIS")
    P("  * It says how accurate the observed part has to be, not how accurate a given approximate method is.")
    P("  * 'block' keeps the signs and nodal pattern and distorts the radial weighting: the error a smaller basis mostly makes.  'additive' is")
    P("    the harsh case, noise on every coefficient including the signs of small ones.")
    return "\n".join(out)


def figures(A, L, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = A["df"]
    cases = list(A["verdicts"])
    fams = list(L.fams)
    fig, axes = plt.subplots(len(fams), len(cases), figsize=(3.9 * len(cases), 3.3 * len(fams)), squeeze=False)
    series = [("completed", "#0072B2", "-", "completed"), ("floor", "#999999", ":", "observed part only"),
              ("learned_S", "#CC79A7", "--", "S-trained"), ("learned_R2", "#D55E00", "--", "R2-trained")]
    for i, fam in enumerate(fams):
        for j, (ob, kind) in enumerate(cases):
            ax = axes[i][j]
            d = df[(df.family == fam) & (df.obs == ob) & (df.kind == kind)]
            for col, c, ls, lab in series:
                if col == "floor" and ob == "atom_weights":
                    continue
                g = d.groupby("sigma")[col].mean()
                ax.plot(g.index, g.values, ls, color=c, marker="o", ms=3, label=lab)
            ax.set_ylim(0, 1)
            ax.set_xlabel("error sigma")
            if j == 0:
                ax.set_ylabel(f"{fam}: overlap with true orbital")
            ax.set_title(f"{ob.replace('_', ' ')} / {kind}", fontsize=9)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage12b_robustness.png", dpi=200)
    plt.close(fig)


def run(code_dir, basis, out_dir, n_control=1, draws=2, n_boot=2000, sym_tol=0.30, n_points=40000, seed=0, make_figs=True):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = build_library(code_dir, basis, sym_tol=sym_tol, n_points=n_points, seed=seed)
    A = analyse(L, n_control, draws, n_boot, np.random.default_rng(seed), verbose=True)
    A["df"].to_csv(out / "stage12b_results.csv", index=False)
    txt = report(A, L, n_control, draws)
    (out / "stage12b_report.txt").write_text(txt, encoding="utf-8")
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
    tmp = Path(tempfile.mkdtemp(prefix="robustness_selftest_"))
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

    def world(name, rule, noise, seed):
        L = build_library(base, "medium", n_points=6000, seed=seed, verbose=False)
        class_cache(L)
        plant(L, rule, seed, noise)
        t0 = time.time()
        A = analyse(L, 1, 1, 300, np.random.default_rng(seed))
        d = A["df"]
        for (ob, kind) in A["verdicts"]:
            g = d[(d.obs == ob) & (d.kind == kind)].groupby("sigma").completed.mean()
            print(f"   [{name}] {ob}/{kind}: " + "  ".join(f"{s}:{v:.2f}" for s, v in g.items()) +
                  f"   sigma*={A['tol'][(ob, kind)]}  {A['verdicts'][(ob, kind)]}")
        print(f"   ({time.time() - t0:.0f} s)")
        return A, L

    print("\n[1] shared motifs: completion falls with the error and is ROBUST at small sigma")
    A, L = world("shared", rnd, 0.1, 2)
    d = A["df"]
    g = d[(d.obs == "metal_atoms") & (d.kind == "additive")].groupby("sigma").completed.mean()
    check(g[1.0] <= g[0.0] + 1e-9, f"additive noise never raises the completion ({g[0.0]:.2f} to {g[1.0]:.2f}; the planted motifs are far apart, so it falls little)")
    gw = d[(d.obs == "atom_weights")].groupby("sigma").completed.mean()
    check(gw[1.0] < gw[0.0] - 0.3, f"weight errors of sigma = 1 clearly lower the retrieval ({gw[0.0]:.2f} to {gw[1.0]:.2f})")
    check(g[0.1] >= g[0.0] - 0.05, f"sigma = 0.1 barely matters ({g[0.1]:.2f} vs {g[0.0]:.2f})")
    check(A["tol"][("metal_atoms", "additive")] is not None and A["tol"][("metal_atoms", "additive")] >= 0.1,
          f"tolerance sigma* = {A['tol'][('metal_atoms', 'additive')]}")

    print("\n[2] independent orbitals: never supported, at any sigma (no false positives)")
    A, _ = world("independent", uniq_rule(), 0.0, 3)
    check(all(v == "FRAGILE" for v in A["verdicts"].values()) and all(s is None for s in A["tol"].values()),
          f"tolerances {sorted({str(s) for s in A['tol'].values()})}")

    print("\n[3] sigma = 0 reproduces the unperturbed completion exactly")
    from orbital_motif_completion import complete
    L = build_library(base, "medium", n_points=6000, seed=5, verbose=False)
    class_cache(L)
    plant(L, rnd, 5, 0.1)
    fam = next(iter(L.fams))
    idx = L.fams[fam]
    rx = [o["Xc"] for o in L.orbs]
    tgt = [g for g in idx if L.orbs[g]["tm"] == "Fe"][:4]
    S = masks(L, fam)["metal_atoms"]
    atoms = np.stack([rx[g][0] for g in idx if L.orbs[g]["tm"] != "Fe"][:16])
    r12, f12, _ = complete(L, fam, atoms, tgt, rx, S, 3)
    r, f = complete_from(L, fam, atoms, tgt, rx, S, 3, [rx[g][0][S] for g in tgt])
    check(np.allclose(r, r12[:, -1]) and np.allclose(f, f12), f"max difference {np.abs(r - r12[:, -1]).max():.1e}")

    print("\n[4] the perturbations do what they say")
    ts = np.random.default_rng(0).normal(size=400)
    blk = np.repeat(np.arange(8), 50)
    a = perturb("additive", 0.5, ts, blk, np.random.default_rng(1))
    check(abs(np.std(a - ts) / np.std(ts) - 0.5) < 0.1, f"additive: relative noise {np.std(a - ts) / np.std(ts):.2f} for sigma = 0.5")
    b = perturb("block", 0.5, ts, blk, np.random.default_rng(1))
    ratio = b / ts
    check(all(np.allclose(ratio[blk == k], ratio[blk == k][0]) for k in range(8)) and np.all(np.sign(b) == np.sign(ts)),
          "block: one positive factor per block, signs untouched")
    check(np.allclose(perturb("additive", 0.0, ts, blk, np.random.default_rng(1)), ts), "sigma = 0 returns the observation unchanged")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage12b_output")
    ap.add_argument("--n-control", type=int, default=1)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_control, a.draws, a.n_boot, a.sym_tol, a.n_points, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
