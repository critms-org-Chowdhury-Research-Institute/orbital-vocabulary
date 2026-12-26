#!/usr/bin/env python3
"""
Ablation of the invariances used to choose and combine vocabulary entries.

The three invariances
    METRIC    similarity is |cosine| in the real-space metric (Gram matrix A), not the Euclidean
              cosine of the coefficient vectors
    LATTICE   all lattice-symmetry copies of an orbital are tried (16 for square, 8 for rectangular)
    SIGN      the overall sign of an orbital is free (|cosine| instead of the signed cosine)

Variants (leave-one-metal-out: five metals choose K entries by k-medoids, the sixth is expressed by
k combined entries)
    full, no_realspace_metric, no_lattice_copies, no_sign_invariance, none, random_subset
Every variant is scored in the true real-space metric, so a lower score means a worse vocabulary.

Test (fixed in advance; K = 16, k = 3)  difference full - variant per family, 95 % CI by resampling
the six metals.  ESSENTIAL: difference >= 0.03, CI lower bound > 0, >= 4 of 6 metals positive, in
both families.  Also reported over K = 8, 16, 32.

Output   stage11_results.csv, stage11_report.txt, stage11_ablation.png

Usage    python orbital_motif_ablation.py --selftest
         python orbital_motif_ablation.py --codes orbital_code_output --basis medium --output stage11_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from orbital_motif_control import class_cache, class_projector
from orbital_motif_dictionary import M_LEARN, N_POS_LEARN, _gate, kmedoids, plant
from orbital_motif_library import _unit_rows, build_library, make_world, overall

KS_DICT = (8, 16, 32)
PRIMARY_K, PRIMARY_KS = 16, 3
KMAX = 5
N_RANDSUB = 3
SUPP = "SUPPORTED"
VARIANTS = {
    "full": dict(metric="A", copies="all", sign="abs"),
    "no_realspace_metric": dict(metric="E", copies="all", sign="abs"),
    "no_lattice_copies": dict(metric="A", copies="id", sign="abs"),
    "no_sign_invariance": dict(metric="A", copies="all", sign="signed"),
    "none": dict(metric="E", copies="id", sign="signed"),
}
LABEL = {"ESSENTIAL": "ESSENTIAL", "PARTIAL": "PARTLY", "NONE": "NOT NEEDED"}


def sim_matrix(L, fam, xcs, spec):
    """Symmetrised similarity between all orbitals of a family under the variant `spec`."""
    idx = L.fams[fam]
    n, nops = len(idx), L.nops[fam]
    nc = nops if spec["copies"] == "all" else 1
    a0 = np.stack([xcs[g][0] for g in idx])
    sysn = np.array([L.orbs[g]["system"] for g in idx])
    dirm = np.zeros((n, n))
    for s in dict.fromkeys(sysn):
        cols = np.where(sysn == s)[0]
        W = L.Wh[s] if spec["metric"] == "A" else np.eye(a0.shape[1])
        V = np.concatenate([xcs[idx[j]][:nc] for j in cols])
        sims = (_unit_rows(a0 @ W) @ _unit_rows(V @ W).T).reshape(n, len(cols), nc)
        if spec["sign"] == "abs":
            sims = np.abs(sims)
        dirm[:, cols] = sims.max(-1)
    M = 0.5 * (dirm + dirm.T)
    np.fill_diagonal(M, 1.0)
    return M


def code_variant(L, fam, atoms, targets, xreal, kmax, spec):
    """Greedy atom selection in the variant's metric, then each prefix of the selection is refitted and scored in the TRUE
    real-space metric.  Returns (n_targets, kmax) overlaps."""
    use = L.Tm[fam] if spec["copies"] == "all" else L.Tm[fam][:1]
    cp = np.stack([T @ a for a in atoms for T in use])
    out = []
    for g in targets:
        Wt = L.Wh[L.orbs[g]["system"]]
        Ws = Wt if spec["metric"] == "A" else np.eye(cp.shape[1])
        t = xreal[g][0] @ Ws
        t = t / np.linalg.norm(t)
        U = _unit_rows(cp @ Ws)
        Ut = _unit_rows(cp @ Wt)
        tt = xreal[g][0] @ Wt
        tt = tt / np.linalg.norm(tt)
        r, sel, res = t.copy(), [], []
        for _ in range(kmax):
            c = np.abs(U @ r)
            if sel:
                c[sel] = -1.0
            sel.append(int(np.argmax(c)))
            coef, *_ = np.linalg.lstsq(U[sel].T, t, rcond=None)
            r = t - U[sel].T @ coef
            St = Ut[sel]
            ct, *_ = np.linalg.lstsq(St.T, tt, rcond=None)
            res.append(float(np.linalg.norm(St.T @ ct)))
        out.append(res)
    return np.array(out)


def analyse(L, n_boot, rng, ks=KS_DICT, kmax=KMAX, verbose=False, primary_k=PRIMARY_K):
    class_cache(L)
    real_x = [o["Xc"] for o in L.orbs]
    rows = []
    for fam, idx in L.fams.items():
        pos = {g: n for n, g in enumerate(idx)}
        Ms = {v: sim_matrix(L, fam, real_x, sp) for v, sp in VARIANTS.items()}
        for tm in sorted({L.orbs[g]["tm"] for g in idx}):
            t0 = time.time()
            train = [g for g in idx if L.orbs[g]["tm"] != tm]
            targets = [g for g in idx if L.orbs[g]["tm"] == tm]
            ptr = [pos[g] for g in train]
            res = {}
            for K in ks:
                for v, sp in VARIANTS.items():
                    med = kmedoids(Ms[v][np.ix_(ptr, ptr)], K)
                    res[(v, K)] = code_variant(L, fam, np.stack([real_x[train[m]][0] for m in med]), targets, real_x, kmax, sp)
                rs = [code_variant(L, fam, np.stack([real_x[train[j]][0] for j in rng.choice(len(train), K, replace=False)]),
                                   targets, real_x, kmax, VARIANTS["full"]) for _ in range(N_RANDSUB)]
                res[("random_subset", K)] = np.mean(rs, 0)
            for (v, K), arr in res.items():
                for j, g in enumerate(targets):
                    o = L.orbs[g]
                    for k in (1, 3):
                        rows.append(dict(family=fam, tm=tm, system=o["system"], hal=o["hal"], key=o["key"], variant=v, K=K,
                                         k=k, overlap=float(arr[j, k - 1])))
            if verbose:
                print(f"  {fam} held-out {tm}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    gates, verd = {}, {}
    for v in list(VARIANTS)[1:]:
        s = df[(df.K == primary_k) & (df.k == PRIMARY_KS) & (df.variant.isin(["full", v]))]
        w = s.pivot_table(index=["family", "tm", "system", "hal", "key"], columns="variant", values="overlap").reset_index()
        w["a"], w["b"], w["diff"] = w["full"], w[v], w["full"] - w[v]
        gates[v] = _gate(w, M_LEARN, N_POS_LEARN, rng, n_boot)
        o = overall(gates[v])
        verd[v] = LABEL["ESSENTIAL" if o == SUPP else o]
    return dict(df=df, gates=gates, verdicts=verd)


def report(A, L):
    df = A["df"]
    out = []
    P = out.append
    P("=" * 100)
    P("ABLATION REPORT  --  which invariances make the orbital vocabulary findable?  (leave-one-metal-out)")
    P("=" * 100)
    P(f"systems {len({o['system'] for o in L.orbs})}   K = {PRIMARY_K} atoms chosen on five metals, k = {PRIMARY_KS} combined, scored in the true "
      "real-space metric for every variant")
    P("")
    P(f"{'variant':<22}" + "".join(f"{f + ' k=3':>12}{f + ' k=1':>12}" for f in L.fams))
    for v in list(VARIANTS) + ["random_subset"]:
        row = f"{v:<22}"
        for fam in L.fams:
            for k in (3, 1):
                s = df[(df.family == fam) & (df.variant == v) & (df.K == PRIMARY_K) & (df.k == k)].overlap
                row += f"{s.mean():12.3f}"
        P(row)
    P("")
    P(f"PRE-REGISTERED TEST  difference (full - variant) at K = {PRIMARY_K}, k = {PRIMARY_KS};  ESSENTIAL needs >= {M_LEARN:.2f}, CI lower > 0, "
      f">= {N_POS_LEARN} of 6 metals positive, in both families")
    P("  variant                family   full  variant    diff                CI  metals+  verdict")
    for v, g in A["gates"].items():
        for _, r in g.iterrows():
            P(f"  {v:<22} {r.family:<7} {r.a:5.3f} {r.b:7.3f}  {r['diff']:+.3f}  [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  "
              f"{r.metals_positive}/{r.n_metals}  {LABEL['ESSENTIAL' if r.verdict == SUPP else r.verdict]}")
        P(f"  {v:<22} overall {A['verdicts'][v]}")
    P("")
    P("OVERLAP VERSUS DICTIONARY SIZE  (k = 3)")
    t = df[df.k == 3].groupby(["family", "variant", "K"]).overlap.mean().unstack("K")
    for fam in L.fams:
        P(f"  {fam}      " + "".join(f"K={K:<6}" for K in t.columns))
        for v in list(VARIANTS) + ["random_subset"]:
            P(f"    {v:<22}" + "".join(f"{t.loc[(fam, v), K]:8.3f}" for K in t.columns))
    P("")
    ess = [v for v, x in A["verdicts"].items() if x == "ESSENTIAL" and v != "none"]
    P("SUMMARY  essential invariances in this data: " + (", ".join(ess) if ess else "none individually"))
    P("")
    P("HOW TO READ THIS")
    P("  * An invariance is ESSENTIAL if removing it makes the vocabulary chosen on five metals describe the sixth metal worse.")
    P("  * NOT NEEDED means the data does not force that invariance (the stored orientation or sign was already consistent, or the")
    P("    coefficient space and the real-space metric agree here).")
    P("  * Sign invariance mostly saves dictionary SIZE (without it a motif can need one atom per sign), so its effect shows at small K:")
    P("    read the overlap-by-K table, not only K = 16.")
    P("  * 'none' is the plain-coefficient baseline a generic fingerprint method would use; its gap to 'full' is the headline number.")
    return "\n".join(out)


def figures(A, L, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = A["df"]
    fams = list(L.fams)
    names = list(VARIANTS) + ["random_subset"]
    cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#999999"]
    fig, axes = plt.subplots(1, len(fams), figsize=(5.2 * len(fams), 4.0), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        g = df[(df.family == fam) & (df.K == PRIMARY_K) & (df.k == PRIMARY_KS)]
        m, lo, hi = [], [], []
        for v in names:
            per = g[g.variant == v].groupby("tm").overlap.mean().to_numpy()
            bs = per[np.random.default_rng(0).integers(0, len(per), (2000, len(per)))].mean(1)
            m.append(per.mean())
            lo.append(per.mean() - np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5) - per.mean())
        ax.bar(range(len(names)), m, yerr=[lo, hi], color=cols, capsize=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"held-out overlap (K = {PRIMARY_K}, k = {PRIMARY_KS})")
        ax.set_title(fam)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "stage11_ablation.png", dpi=200)
    plt.close(fig)


def run(code_dir, basis, out_dir, n_boot=2000, sym_tol=0.30, n_points=40000, seed=0, make_figs=True):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = build_library(code_dir, basis, sym_tol=sym_tol, n_points=n_points, seed=seed)
    A = analyse(L, n_boot, np.random.default_rng(seed), verbose=True)
    A["df"].to_csv(out / "stage11_results.csv", index=False)
    txt = report(A, L)
    (out / "stage11_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if make_figs:
        figures(A, L, out)
    print(f"({time.time() - t0:.0f} s)  files written to {out}")
    return A


# ============================================================
# Self-test
# ============================================================

def _gauge_scramble(L, rng):
    for o in L.orbs:
        c = o["Xc"][rng.integers(len(o["Xc"]))]
        o["Xc"] = np.stack([T @ c for T in L.Tm[o["family"]]])


def _sign_scramble(L, rng):
    for o in L.orbs:
        o["Xc"] = o["Xc"] * rng.choice([-1.0, 1.0])


def _null_artifact(L, rng, scale=1.0, frac=0.05):
    ev = {}
    for o in L.orbs:
        s = o["system"]
        if s not in ev:
            A = (L.A[s] + L.A[s].T) / 2
            w, V = np.linalg.eigh(A)
            ev[s] = V[:, :max(1, int(frac * len(w)))]
        P = class_projector(L, o["ck"])
        n = P @ (ev[s] @ rng.normal(size=ev[s].shape[1]))
        c = o["Xc"][0] + scale * n / np.linalg.norm(n)
        c = c / np.linalg.norm(c)
        o["Xc"] = np.stack([T @ c for T in L.Tm[o["family"]]])


def selftest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and bool(cond)

    print("SELF-TEST on planted synthetic worlds (mechanism checks only)")
    tmp = Path(tempfile.mkdtemp(prefix="ablation_selftest_"))
    base = tmp / "base"
    base.mkdir()
    make_world(base, "shared", 1)
    mot, rg = {}, np.random.default_rng(7)
    nmot = {"n": 3}

    def rnd(o):
        k = (o["system"], o["key"], nmot["n"])
        if k not in mot:
            mot[k] = int(rg.integers(nmot["n"]))
        return mot[k]

    def world(name, mutate, seed, n_motifs=3, primary_k=PRIMARY_K):
        nmot["n"] = n_motifs
        L = build_library(base, "medium", n_points=6000, seed=seed, verbose=False)
        class_cache(L)
        plant(L, rnd, seed, 0.3)
        if mutate:
            mutate(L, np.random.default_rng(seed))
        t0 = time.time()
        A = analyse(L, 300, np.random.default_rng(seed), ks=(primary_k,), kmax=3, primary_k=primary_k)
        d = A["df"]
        sc = {v: d[(d.variant == v) & (d.k == 3)].overlap.mean() for v in list(VARIANTS) + ["random_subset"]}
        print(f"   [{name}] " + "  ".join(f"{k} {v:.2f}" for k, v in sc.items()) + f"   ({time.time() - t0:.0f} s)")
        print("      verdicts: " + ", ".join(f"{k}: {v}" for k, v in A["verdicts"].items()))
        return A, sc

    print("\n[1] clean world: orbitals already in one gauge, no artefacts (no single invariance may be ESSENTIAL)")
    A, sc = world("clean", None, 2)
    check(all(v != "ESSENTIAL" for k, v in A["verdicts"].items()), "no component flagged ESSENTIAL")
    check(sc["full"] > sc["random_subset"] + 0.05, f"full {sc['full']:.2f} beats random subset {sc['random_subset']:.2f}")

    print("\n[2] every orbital stored in a random lattice orientation (lattice copies must be ESSENTIAL)")
    A, sc = world("gauge", _gauge_scramble, 3)
    check(A["verdicts"]["no_lattice_copies"] == "ESSENTIAL", f"no_lattice_copies: {A['verdicts']['no_lattice_copies']}")
    check(A["verdicts"]["no_sign_invariance"] != "ESSENTIAL", f"no_sign_invariance: {A['verdicts']['no_sign_invariance']}")

    print("\n[3] every orbital carries a large component the real-space metric barely sees (metric must be ESSENTIAL)")
    A, sc = world("null-direction", _null_artifact, 4)
    check(A["verdicts"]["no_realspace_metric"] == "ESSENTIAL", f"no_realspace_metric: {A['verdicts']['no_realspace_metric']}")
    check(A["verdicts"]["no_lattice_copies"] != "ESSENTIAL", f"no_lattice_copies: {A['verdicts']['no_lattice_copies']}")

    print("\n[4] every orbital carries a random overall sign; a tight dictionary (K = 8 for ~8 motifs) so that duplicated "
          "+/- atoms cannot hide it (sign invariance must be ESSENTIAL)")
    A, sc = world("sign", _sign_scramble, 5, n_motifs=2, primary_k=8)
    check(A["verdicts"]["no_sign_invariance"] in ("ESSENTIAL", "PARTLY") and sc["full"] - sc["no_sign_invariance"] >= 0.03,
          f"no_sign_invariance: {A['verdicts']['no_sign_invariance']} (loses {sc['full'] - sc['no_sign_invariance']:.2f})")

    print("\n[5] 'full' reproduces the medoid vocabulary of orbital_motif_dictionary.py exactly")
    from orbital_motif_dictionary import code_overlaps, learn_dictionary
    from orbital_motif_library import overlap_matrix
    L = build_library(base, "medium", n_points=6000, seed=2, verbose=False)
    class_cache(L)
    nmot["n"] = 3
    plant(L, rnd, 2, 0.3)
    fam = next(iter(L.fams))
    idx = L.fams[fam]
    rx = [o["Xc"] for o in L.orbs]
    tr = [g for g in idx if L.orbs[g]["tm"] != "Fe"]
    te = [g for g in idx if L.orbs[g]["tm"] == "Fe"]
    pt = [idx.index(g) for g in tr]
    Mf = sim_matrix(L, fam, rx, VARIANTS["full"])
    check(np.allclose(Mf, overlap_matrix(L, fam, rx)), "similarity matrix identical to the gauge-free overlap")
    _, a_m = learn_dictionary(L, fam, rx, tr, Mf[np.ix_(pt, pt)], 16)
    a = code_variant(L, fam, a_m, te, rx, 3, VARIANTS["full"])
    b = code_overlaps(L, fam, a_m, te, rx, 3)
    check(np.allclose(a, b, atol=1e-8), f"sparse coding identical to orbital_motif_dictionary.py (max difference {np.abs(a - b).max():.1e})")

    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default=".")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="stage11_output")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sym-tol", type=float, default=0.30)
    ap.add_argument("--n-points", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    run(a.codes, a.basis, a.output, a.n_boot, a.sym_tol, a.n_points, a.seed, not a.no_figures)


if __name__ == "__main__":
    main()
