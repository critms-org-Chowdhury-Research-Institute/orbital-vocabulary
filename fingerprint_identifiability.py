#!/usr/bin/env python3
"""
Identifiability of an orbital from a rotation-invariant fingerprint, and recovery from few measurements.

All quantities are computed per system on the atom-centred code of orbital_code_ceiling.py.

Experiment 1, fingerprint twins
    The invariant fingerprint F is the atom-resolved power spectrum
        P_{a,l}[e,e'] = sum_m c_{a,e,lm} c_{a,e',lm}
    for every atom a and l in {0,1,2}.  F does not change when the local axes of any atom are
    rotated independently.  Rotating every atom's frame at random therefore gives a twin: a
    different function with exactly the same fingerprint.  Reported per orbital: the overlap with
    its twins, the best overlap any decoder that sees only F can reach (its l = 0 content), the
    fingerprint change under twinning (machine precision) and the fingerprint size.

Experiment 2, recovery curves
    Linear measurements of the DFT orbital (random pixels, geometry-designed probe points, random
    projections) are decoded by ridge regression or by group orthogonal matching pursuit over atoms.
    Fidelity is the overlap with the DFT orbital.

Experiment 3, code ceiling
    Overlap of the least-squares code with the DFT orbital.

Output   twin_test.csv, recovery_curves.csv, recovery_summary.csv, recovery_curve.png, twin_overlap.png

Usage    python fingerprint_identifiability.py --selftest
         python fingerprint_identifiability.py --database DB --output identifiability_output
"""

from __future__ import annotations

import argparse
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg import qr as sp_qr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orbital_io import (  # noqa: E402
    ELEMENT_Z, ORBITAL_KEYS, composition_features, discover, grid_axes,
    load_grid, parse_system, read_cube_header, resolve_cube, resolve_npz,
)
from orbital_code_ceiling import (  # noqa: E402
    BASIS_SETS, L_SLICES, design_matrix, grid_chunks, solid_harmonics,
)

DESIGNS = ["pix_random", "pix_pivot", "gauss"]
DECODERS = ["ridge", "gomp"]


# ============================================================
# Fit pass: Gram matrix, projections, and a pixel pool in ONE sweep
# ============================================================

def fit_pass(psis, xs, ys, zs, dv, atoms_xyz, exps, pool_size, rng, lam_rel=1e-10):
    """Least-squares code for several orbitals on the same grid + a random pixel pool.

    psis: (norb, nx, ny, nz). Returns dict with
      A (n,n)       Gram matrix (tiny ridge added)       C (n,norb)  code
      B (n,norb)    <phi_k|psi>                          pp (norb)   <psi|psi>
      phi_pool (P,n) basis at pool points                psi_pool (P,norb) orbital at pool points
    """
    norb = psis.shape[0]
    ny, nz = len(ys), len(zs)
    ntot = len(xs) * ny * nz
    P = int(min(pool_size, ntot))
    pool_idx = np.sort(rng.choice(ntot, size=P, replace=False))
    n = len(atoms_xyz) * len(exps) * 9
    A = np.zeros((n, n))
    B = np.zeros((n, norb))
    pp = np.zeros(norb)
    phi_pool, psi_pool = [], []
    for i0, nxc, pts in grid_chunks(xs, ys, zs):
        lo, hi = i0 * ny * nz, (i0 + nxc) * ny * nz
        phi = design_matrix(pts, atoms_xyz, exps)
        v = psis[:, i0:i0 + nxc].reshape(norb, -1)
        A += phi.T @ phi
        B += phi.T @ v.T
        pp += np.sum(v * v, axis=1)
        a, b = np.searchsorted(pool_idx, lo), np.searchsorted(pool_idx, hi)
        if b > a:
            loc = pool_idx[a:b] - lo
            phi_pool.append(phi[loc])
            psi_pool.append(v[:, loc].T)
    A *= dv
    B *= dv
    pp *= dv
    A = A + lam_rel * np.trace(A) / n * np.eye(n)
    L = cholesky(A, lower=True)
    C = solve_triangular(L.T, solve_triangular(L, B, lower=True), lower=False)
    return {"A": A, "L": L, "C": C, "B": B, "pp": pp,
            "phi_pool": np.vstack(phi_pool), "psi_pool": np.vstack(psi_pool), "n": n}


def overlap_and_err(c, A, B_k, pp_k):
    cAc = float(c @ A @ c)
    num = float(c @ B_k)
    ov = num / np.sqrt(max(pp_k * cAc, 1e-300))
    err = np.sqrt(max(pp_k - 2.0 * num + cAc, 0.0) / pp_k)
    return float(ov), float(err)


# ============================================================
# Experiment 1: twins
# ============================================================

_S0_PTS = np.random.default_rng(12345).normal(size=(80, 3))
_S0 = solid_harmonics(*_S0_PTS.T)
_S0_PINV = np.linalg.pinv(_S0)


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def local_rotation_matrix(R):
    """M (9x9, orthogonal, block diagonal in l) with phi_k(R^T d) = sum_j M_kj phi_j(d).
    A coefficient block c (row) of an atom becomes c @ M when the atom's frame is rotated."""
    S1 = solid_harmonics(*(_S0_PTS @ R).T)
    return (_S0_PINV @ S1).T


def atom_fingerprint(cb):
    """Atom-resolved power spectrum. cb: (n_atoms, n_exp, 9) -> (n_atoms, 3*E(E+1)/2)."""
    iu = np.triu_indices(cb.shape[1])
    feats = []
    for sl in L_SLICES.values():
        blk = cb[:, :, sl]
        Pm = np.einsum("aem,afm->aef", blk, blk)
        feats.append(Pm[:, iu[0], iu[1]])
    return np.concatenate(feats, axis=1)


def atom_support(c, A, B_k, pp_k, n_atoms, n_exp):
    """Decoder-free sparsity: overlap of the best k-atom approximation of the DFT orbital.
    Atoms are ranked by their share c_a . (A c)_a of the orbital norm; each k-atom
    approximation is the least-squares fit restricted to those atoms. Returns the number
    of atoms needed for overlap >= 0.90 / 0.95 / 0.99 and the overlap with 1, 3, 6 atoms."""
    nb = n_exp * 9
    Ac = A @ c
    share = np.array([c[a * nb:(a + 1) * nb] @ Ac[a * nb:(a + 1) * nb] for a in range(n_atoms)])
    order = np.argsort(-share)
    ovs = []
    for k in range(1, n_atoms + 1):
        idx = np.concatenate([np.arange(a * nb, (a + 1) * nb) for a in order[:k]])
        Askl = A[np.ix_(idx, idx)]
        cs = np.linalg.solve(Askl, B_k[idx])
        ovs.append(float(np.sqrt(max(B_k[idx] @ cs, 0.0) / pp_k)))
    ovs = np.array(ovs)

    def need(th):
        ok = np.where(ovs >= th)[0]
        return int(ok[0] + 1) if len(ok) else n_atoms + 1
    return {"n_atoms": n_atoms, "k_atoms_90": need(0.90), "k_atoms_95": need(0.95),
            "k_atoms_99": need(0.99), "atoms_ov_1": float(ovs[0]),
            "atoms_ov_3": float(ovs[min(2, n_atoms - 1)]),
            "atoms_ov_6": float(ovs[min(5, n_atoms - 1)])}


def twin_test(c, A, n_atoms, n_exp, K, rng):
    cb = c.reshape(n_atoms, n_exp, 9)
    nc = float(c @ A @ c)
    F0 = atom_fingerprint(cb)
    ov, inv_err = [], 0.0
    for t in range(K):
        Ms = [local_rotation_matrix(random_rotation(rng)) for _ in range(n_atoms)]
        ct = np.stack([cb[a] @ Ms[a] for a in range(n_atoms)])
        if t < 3:
            inv_err = max(inv_err, float(np.abs(atom_fingerprint(ct) - F0).max()))
        ctv = ct.reshape(-1)
        ov.append(float(ctv @ A @ c) / np.sqrt(nc * float(ctv @ A @ ctv)))
    c0 = cb.copy()
    c0[:, :, 1:] = 0.0
    c0v = c0.reshape(-1)
    l0 = float(c0v @ A @ c) / np.sqrt(nc * max(float(c0v @ A @ c0v), 1e-300))
    ov = np.array(ov)
    return {"twin_overlap_mean": float(ov.mean()), "twin_overlap_std": float(ov.std()),
            "twin_overlap_min": float(ov.min()), "twin_overlap_max": float(ov.max()),
            "twin_overlaps": ov, "l0_ceiling": l0, "fp_invariance": inv_err,
            "n_fp_entries": int(F0.size)}


# ============================================================
# Experiment 2: measurements and decoders
# ============================================================

def make_measurement(design, m, fit, piv_order, rng):
    """Return (Phi_m (m,n), Y (m,norb), val (m,) bool).

    `val` marks measurements reserved for choosing regularisation / sparsity. They must be
    statistically independent of the training measurements: random pixels are distinct
    points; for the Gaussian sensor, the validation rows mix a DISJOINT half of the pool
    (otherwise validation rows share pixels with training rows and selection leaks).
    """
    phi, psi = fit["phi_pool"], fit["psi_pool"]
    P = phi.shape[0]
    if design in ("pix_random", "pix_pivot"):
        if design == "pix_random":
            idx = rng.choice(P, size=min(m, P), replace=False)
        else:
            idx = piv_order[:m]
        mm = len(idx)
        val = np.zeros(mm, dtype=bool)
        if mm >= 20:
            val[rng.choice(mm, size=max(4, mm // 5), replace=False)] = True
        return phi[idx], psi[idx], val
    if design == "gauss":
        nv = max(4, m // 5) if m >= 20 else 0
        nt = m - nv
        perm = rng.permutation(P)
        h1, h2 = perm[: P // 2], perm[P // 2:]
        S1 = rng.normal(size=(nt, len(h1))) / np.sqrt(nt)
        Phi, Y = [S1 @ phi[h1]], [S1 @ psi[h1]]
        val = np.zeros(m, dtype=bool)
        if nv:
            S2 = rng.normal(size=(nv, len(h2))) / np.sqrt(nv)
            Phi.append(S2 @ phi[h2])
            Y.append(S2 @ psi[h2])
            val[nt:] = True
        return np.vstack(Phi), np.vstack(Y), val
    raise ValueError(design)


def pivot_order(fit, rng):
    """Geometry-only probe ordering: pivoted QR of the whitened basis at the pool points."""
    n = fit["n"]
    Wfull = solve_triangular(fit["L"].T, np.eye(n), lower=False)
    M = fit["phi_pool"] @ Wfull                       # (P, n)
    _, piv = sp_qr(M.T, mode="r", pivoting=True)
    head = list(piv[:n])
    rest = np.setdiff1d(np.arange(M.shape[0]), head)
    rng.shuffle(rest)
    return np.array(head + list(rest))


def ridge_decode(Phi_m, Y, Wfull, lam_rels, val):
    """Min-norm / Tikhonov decode in the whitened code. Returns C_hat (n, norb).
    The regularisation is chosen on the validation rows `val`, then refit on all rows."""
    Bop = Phi_m @ Wfull

    def solve(Bm, Ym, lam_rel):
        U, sv, Vt = np.linalg.svd(Bm, full_matrices=False)
        lam = lam_rel * sv[0] ** 2
        return Vt.T @ ((sv / (sv ** 2 + lam))[:, None] * (U.T @ Ym))

    lam = lam_rels[len(lam_rels) // 2]
    if len(lam_rels) > 1 and val is not None and val.sum() >= 4:
        tr = ~val
        errs = np.array([np.sum((Bop[val] @ solve(Bop[tr], Y[tr], lr) - Y[val]) ** 2)
                         for lr in lam_rels])
        # conservative rule: the most regularised value within 25% of the best
        # validation error (the plain argmin is unstable when m is close to n_code)
        ok = np.where(errs <= 1.25 * errs.min())[0]
        lam = lam_rels[int(ok.max())]
    return Wfull @ solve(Bop, Y, lam)


def ridge_ls(M, y, lam_rel=1e-4):
    """Tikhonov least squares; the part of the DFT orbital outside the code acts like noise."""
    U, sv, Vt = np.linalg.svd(M, full_matrices=False)
    lam = lam_rel * sv[0] ** 2
    return Vt.T @ ((sv / (sv ** 2 + lam)) * (U.T @ y))


def omp_path(Bg, y, kmax):
    m = len(y)
    Qs = []
    for Bk in Bg:
        U, s, _ = np.linalg.svd(Bk, full_matrices=False)
        r = int(np.sum(s > 1e-8 * max(s[0], 1e-300)))
        Qs.append(U[:, :r])
    sel, path = [], []
    res = y.copy()
    ny = np.linalg.norm(y)
    for _ in range(min(kmax, len(Bg))):
        scores = np.array([-1.0 if g in sel else np.linalg.norm(Q.T @ res)
                           for g, Q in enumerate(Qs)])
        g = int(np.argmax(scores))
        sel.append(g)
        M = np.hstack([Bg[i] for i in sel])
        coef = ridge_ls(M, y)
        res = y - M @ coef
        path.append((list(sel), coef))
        if np.linalg.norm(res) < 1e-9 * max(ny, 1e-300):
            break
    return path


def gomp_decode_one(Phi_m, y, groups, Wg, kmax, val):
    """Group-OMP over atoms; the number of atoms is chosen on the validation rows."""
    m = len(y)
    Bg = [Phi_m[:, idx] @ W for idx, W in zip(groups, Wg)]
    full = omp_path(Bg, y, kmax)
    if val is not None and val.sum() >= 4:
        tr = ~val
        ptr = omp_path([b[tr] for b in Bg], y[tr], kmax)
        errs = []
        for sel, coef in ptr:
            M = np.hstack([Bg[i][val] for i in sel])
            errs.append(np.sum((M @ coef - y[val]) ** 2))
        k = int(np.argmin(errs)) + 1
    else:
        k = min(2, len(full))
    k = min(k, len(full))
    sel, coef = full[k - 1]
    n = Phi_m.shape[1]
    c = np.zeros(n)
    pos = 0
    for g in sel:
        d = Wg[g].shape[0]
        c[groups[g]] = Wg[g] @ coef[pos:pos + d]
        pos += d
    return c, k


def prepare_groups(fit, n_atoms, n_exp):
    nb = n_exp * 9
    groups, Wg = [], []
    for a in range(n_atoms):
        idx = np.arange(a * nb, (a + 1) * nb)
        Agg = fit["A"][np.ix_(idx, idx)]
        Lg = cholesky(Agg + 1e-12 * np.trace(Agg) / nb * np.eye(nb), lower=True)
        groups.append(idx)
        Wg.append(solve_triangular(Lg.T, np.eye(nb), lower=False))
    return groups, Wg


def recovery_curves(fit, n_atoms, n_exp, m_list, reps, noise, kmax, lam_rels, rng, meta):
    n = fit["n"]
    A, B, pp = fit["A"], fit["B"], fit["pp"]
    norb = B.shape[1]
    Wfull = solve_triangular(fit["L"].T, np.eye(n), lower=False)
    groups, Wg = prepare_groups(fit, n_atoms, n_exp)
    piv = pivot_order(fit, rng)
    rows = []
    for design in DESIGNS:
        for m in m_list:
            n_rep = 1 if design == "pix_pivot" else reps
            for rep in range(n_rep):
                Phi_m, Y, val = make_measurement(design, m, fit, piv, rng)
                if noise > 0:
                    Y = Y + noise * np.std(Y, axis=0, keepdims=True) * rng.normal(size=Y.shape)
                Chat = ridge_decode(Phi_m, Y, Wfull, lam_rels, val)
                for k in range(norb):
                    ov, err = overlap_and_err(Chat[:, k], A, B[:, k], pp[k])
                    rows.append({**meta[k], "design": design, "decoder": "ridge", "m": int(m),
                                 "rep": rep, "overlap": ov, "rel_err": err, "k_atoms": np.nan})
                    c, ksel = gomp_decode_one(Phi_m, Y[:, k], groups, Wg, kmax, val)
                    ov, err = overlap_and_err(c, A, B[:, k], pp[k])
                    rows.append({**meta[k], "design": design, "decoder": "gomp", "m": int(m),
                                 "rep": rep, "overlap": ov, "rel_err": err, "k_atoms": ksel})
    return rows


# ============================================================
# Loading
# ============================================================

def load_system(system, recs, idx_dir, stride):
    parsed = parse_system(system)
    if parsed is None:
        return None, [f"{system}: name not parsable; skipped"]
    metal_Z = ELEMENT_Z[parsed[0]]
    msgs = []
    header = None
    for key in ORBITAL_KEYS:
        if key in recs:
            cube = resolve_cube(recs[key], idx_dir, key)
            if cube is not None:
                header = read_cube_header(cube)
                break
    if header is None:
        return None, [f"{system}: no cube header; skipped"]
    groups = {}
    for key in ORBITAL_KEYS:
        rec = recs.get(key)
        if rec is None:
            continue
        npz = resolve_npz(rec, idx_dir, key)
        if npz is None:
            msgs.append(f"{system}/{key}: npz missing")
            continue
        try:
            arr, akey, nmeta = load_grid(npz)
            cube = resolve_cube(rec, idx_dir, key)
            h = read_cube_header(cube) if cube is not None else header
            if h["shape"] == arr.shape:
                origin, vecs = h["origin"], h["vectors"]
            else:
                origin = nmeta["origin"]
                vecs = np.vstack([nmeta["voxel_x"], nmeta["voxel_y"], nmeta["voxel_z"]])
            xs, ys, zs, dv = grid_axes(arr.shape, origin, *vecs)
            psi = arr if akey == "psi" else np.sqrt(np.clip(arr, 0, None))
            psi = psi[::stride, ::stride, ::stride]
            xs, ys, zs = xs[::stride], ys[::stride], zs[::stride]
            dve = dv * stride ** 3
            psi = psi / np.sqrt(np.sum(psi ** 2) * dve)
            gk = (psi.shape, round(float(xs[0]), 6), round(float(zs[0]), 6))
            groups.setdefault(gk, {"axes": (xs, ys, zs), "dv": dve, "keys": [], "psi": []})
            groups[gk]["keys"].append(key)
            groups[gk]["psi"].append(psi)
        except Exception as exc:  # noqa: BLE001
            msgs.append(f"{system}/{key}: {type(exc).__name__}: {exc}")
    return {"xyz": header["xyz"], "Z": header["Z"], "groups": groups, "metal_Z": metal_Z}, msgs


def process_system(system, recs, idx_dir, opt):
    warnings.filterwarnings("ignore")
    seed = opt["seed"] + zlib.crc32(system.encode()) % 100000
    rng = np.random.default_rng(seed)
    ld, msgs = load_system(system, recs, idx_dir, opt["stride"])
    if ld is None:
        return [], [], msgs
    exps = BASIS_SETS[opt["basis"]]
    comp = composition_features(system)
    xyz = ld["xyz"]
    n_atoms, n_exp = len(xyz), len(exps)
    twin_rows, curve_rows = [], []
    for g in ld["groups"].values():
        xs, ys, zs = g["axes"]
        P = np.stack(g["psi"], axis=0)
        fit = fit_pass(P, xs, ys, zs, g["dv"], xyz, exps, opt["pool"], rng)
        meta = [{"system": system, "orbital": k, "tm": comp.get("tm"),
                 "halogen": comp.get("halogen"), "family": comp.get("family")}
                for k in g["keys"]]
        for k, key in enumerate(g["keys"]):
            fov, ferr = overlap_and_err(fit["C"][:, k], fit["A"], fit["B"][:, k], fit["pp"][k])
            tw = twin_test(fit["C"][:, k], fit["A"], n_atoms, n_exp, opt["twins"], rng)
            ovs = tw.pop("twin_overlaps")
            sup = atom_support(fit["C"][:, k], fit["A"], fit["B"][:, k], fit["pp"][k],
                               n_atoms, n_exp)
            twin_rows.append({**meta[k], **sup, "n_code": fit["n"], "fit_overlap": fov,
                              "fit_rel_err": ferr, **tw,
                              "_twin_overlaps": ovs})
        if opt["m_list"]:
            curve_rows += recovery_curves(fit, n_atoms, n_exp, opt["m_list"], opt["reps"],
                                          opt["noise"], opt["kmax"], opt["lam_rels"], rng, meta)
    return twin_rows, curve_rows, msgs


# ============================================================
# Self-test
# ============================================================

def selftest():
    rng = np.random.default_rng(3)
    print("1) Local-frame rotation matrices")
    errs, orth = [], []
    exps = BASIS_SETS["small"]
    for _ in range(5):
        R = random_rotation(rng)
        M = local_rotation_matrix(R)
        orth.append(np.abs(M.T @ M - np.eye(9)).max())
        pts = rng.normal(size=(50, 3)) * 2
        phi0 = design_matrix(pts, np.zeros((1, 3)), exps)
        phiR = design_matrix(pts, np.zeros((1, 3)), exps, R)
        Mb = np.kron(np.eye(len(exps)), M)
        errs.append(np.abs(phiR - phi0 @ Mb.T).max())
    print(f"   max |M^T M - I| = {max(orth):.1e}; max |phi(R^T d) - phi(d) M^T| = {max(errs):.1e}")

    print("2) Fingerprint invariance under independent per-atom rotations")
    na, ne = 6, len(exps)
    cb = rng.normal(size=(na, ne, 9))
    F0 = atom_fingerprint(cb)
    Ms = [local_rotation_matrix(random_rotation(rng)) for _ in range(na)]
    ct = np.stack([cb[a] @ Ms[a] for a in range(na)])
    print(f"   max |F(c) - F(twin)| = {np.abs(atom_fingerprint(ct) - F0).max():.1e};  "
          f"max |c - twin| = {np.abs(ct - cb).max():.2f}  (twin really differs)")

    print("3) Synthetic end-to-end: orbital supported on 2 of 6 atoms")
    xyz = rng.normal(size=(na, 3)) * 2.5
    ax = np.arange(-9, 9, 0.45)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    phi = design_matrix(grid_pts, xyz, exps)
    n = phi.shape[1]
    c_true = np.zeros(n)
    nb = ne * 9
    for a in (1, 4):
        c_true[a * nb:(a + 1) * nb] = rng.normal(size=nb)
    psi = (phi @ c_true).reshape(len(ax), len(ax), len(ax))
    dv = 0.45 ** 3
    psi /= np.sqrt(np.sum(psi ** 2) * dv)
    fit = fit_pass(psi[None], ax, ax, ax, dv, xyz, exps, 4000, rng)
    ov, _ = overlap_and_err(fit["C"][:, 0], fit["A"], fit["B"][:, 0], fit["pp"][0])
    print(f"   code ceiling overlap = {ov:.5f}  (n_code = {n})")
    meta = [{"system": "t", "orbital": "o", "tm": "", "halogen": "", "family": ""}]
    rows = recovery_curves(fit, na, ne, [30, 60, 120, 240, 600], 2, 0.0, 6,
                           [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1], rng, meta)
    df = pd.DataFrame(rows)
    print(df.groupby(["decoder", "design", "m"])["overlap"].mean().unstack("m").round(3).to_string())
    print("   expected: gomp reaches ~1 with m << n_code for the sparse orbital;"
          " ridge needs m ~ n_code.")


# ============================================================
# Report and figures
# ============================================================

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
COL = {"pix_random": "#257de0", "pix_pivot": "#f47230", "gauss": "#00b894"}
MRK = {"pix_random": "o", "pix_pivot": "s", "gauss": "^"}
LAB = {"pix_random": "random pixels", "pix_pivot": "designed probe points (geometry only)",
       "gauss": "random global projections"}
DEC_TITLE = {"ridge": "Decoder: ridge (no structure prior)",
             "gomp": "Decoder: group-OMP (few-atom prior)"}


def style_axes(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def make_figures(curves, twins, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_code = int(twins["n_code"].median())
    fit_med = float(twins["fit_overlap"].median())
    l0_med = float(twins["l0_ceiling"].median())
    tw_med = float(twins["twin_overlap_mean"].median())

    if len(curves):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, facecolor=SURF)
        per = (curves.groupby(["decoder", "design", "m", "system", "orbital"])["overlap"]
               .mean().reset_index())
        for ax, dec in zip(axes, DECODERS):
            style_axes(ax)
            d = per[per.decoder == dec]
            for design in DESIGNS:
                s = d[d.design == design].groupby("m")["overlap"]
                med = s.median()
                lo, hi = s.quantile(0.25), s.quantile(0.75)
                ax.fill_between(med.index, lo, hi, color=COL[design], alpha=0.14, linewidth=0)
                ax.plot(med.index, med.values, color=COL[design], linewidth=1.8,
                        marker=MRK[design], markersize=6, markeredgecolor=SURF,
                        markeredgewidth=1.0, label=LAB[design])
            ax.axhline(fit_med, color=INK2, linestyle="--", linewidth=1.0)
            ax.axhline(l0_med, color=INK2, linestyle=":", linewidth=1.2)
            ax.axvline(n_code, color="#b8b8b8", linewidth=1.0, zorder=0)
            xmin, xmax = per.m.min(), per.m.max()
            ax.text(xmax, fit_med + 0.015, "code ceiling (m = infinity)", color=INK2,
                    fontsize=8, ha="right", va="bottom")
            ax.text(xmin, l0_med - 0.02, "best decoder from the invariant fingerprint alone",
                    color=INK2, fontsize=8, ha="left", va="top")
            ax.text(n_code * 1.04, -0.18, f"n_code = {n_code}", color=INK2, fontsize=8,
                    ha="left", va="bottom")
            ax.set_xscale("log")
            ms = sorted(per.m.unique())
            ax.set_xticks(ms)
            ax.set_xticklabels([str(v) for v in ms], fontsize=8)
            ax.minorticks_off()
            ax.set_xlabel("number of measurements m", color=INK2, fontsize=9)
            ax.set_title(DEC_TITLE[dec], color=INK, fontsize=10, loc="left")
            ax.set_ylim(-0.2, 1.04)
        axes[0].set_ylabel("overlap with DFT orbital (median, IQR band)", color=INK2, fontsize=9)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9,
                   labelcolor=INK)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(out / "recovery_curve.png", dpi=200, facecolor=SURF)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0), facecolor=SURF)
    style_axes(ax)
    allov = np.concatenate(list(twins["_twin_overlaps"]))
    ax.hist(allov, bins=40, color=COL["pix_random"], edgecolor=SURF, linewidth=0.8)
    ax.axvline(l0_med, color=INK2, linestyle=":", linewidth=1.2)
    ax.text(l0_med, ax.get_ylim()[1] * 0.97, " best decoder (median)", color=INK2, fontsize=8,
            ha="left", va="top")
    ax.set_xlabel("overlap between an orbital and its fingerprint twin", color=INK2, fontsize=9)
    ax.set_ylabel("orbital-twin pairs", color=INK2, fontsize=9)
    ax.set_title("Same invariant fingerprint, different orbital", color=INK, fontsize=10,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out / "twin_overlap.png", dpi=200, facecolor=SURF)
    plt.close(fig)


def report(twins, curves):
    print("\n=== EXPERIMENT 1: FINGERPRINT TWINS ===")
    print(f"orbitals analysed:                  {len(twins)}")
    print(f"invertible code size (n_code):      {int(twins.n_code.median())}")
    print(f"invariant fingerprint size:         {int(twins.n_fp_entries.median())} entries")
    print(f"fingerprint changed by twinning:    max {twins.fp_invariance.max():.1e}  (should be ~1e-12)")
    print(f"code ceiling overlap (median/min):  {twins.fit_overlap.median():.4f} / {twins.fit_overlap.min():.4f}")
    print(f"twin overlap, mean over twins:      median {twins.twin_overlap_mean.median():.3f}, "
          f"range {twins.twin_overlap_mean.min():.3f} .. {twins.twin_overlap_mean.max():.3f}")
    print(f"best decoder from F alone (l=0):    median {twins.l0_ceiling.median():.3f}, "
          f"range {twins.l0_ceiling.min():.3f} .. {twins.l0_ceiling.max():.3f}")
    print(f"atoms needed for overlap >=0.90 / 0.95 / 0.99 (median, of {int(twins.n_atoms.median())}): "
          f"{twins.k_atoms_90.median():.0f} / {twins.k_atoms_95.median():.0f} / "
          f"{twins.k_atoms_99.median():.0f}")
    print(f"overlap using only the best 1 / 3 / 6 atoms (median): "
          f"{twins.atoms_ov_1.median():.3f} / {twins.atoms_ov_3.median():.3f} / "
          f"{twins.atoms_ov_6.median():.3f}")
    print("Reading: twins share the fingerprint to machine precision but are different "
          "functions. A twin is a function in the code span, not necessarily a valid DFT "
          "orbital; a learned prior over valid orbitals may narrow the ambiguity.")
    if len(curves):
        per = (curves.groupby(["decoder", "design", "m", "system", "orbital"])["overlap"]
               .mean().reset_index())
        med = per.groupby(["decoder", "design", "m"])["overlap"].median().unstack("m")
        print("\n=== EXPERIMENT 2: RECOVERY (median overlap with the DFT orbital) ===")
        print(med.round(3).to_string())
        target = 0.95 * twins.fit_overlap.median()
        print(f"\nsmallest m reaching 95% of the code ceiling ({target:.3f}):")
        for (dec, des), row in med.iterrows():
            ok = row[row >= target]
            print(f"  {dec:5s} {des:11s} {'not reached' if ok.empty else int(ok.index[0])}")
        g = curves[curves.decoder == "gomp"].groupby(["design", "m"])["k_atoms"].median()
        print("\nmedian number of atoms chosen by group-OMP:")
        print(g.unstack("m").round(1).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--database")
    p.add_argument("--output")
    p.add_argument("--basis", default="medium", choices=list(BASIS_SETS))
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--pool", type=int, default=6000, help="random grid pixels available to the sensors")
    p.add_argument("--m-list", default="8,16,32,64,128,256,384,512,768,1024")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--noise", type=float, default=0.0, help="relative noise on measurements")
    p.add_argument("--kmax", type=int, default=10, help="max atoms for group-OMP")
    p.add_argument("--twins", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--max-systems", type=int, default=0)
    p.add_argument("--no-curves", action="store_true", help="only experiments 1 and 3")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()

    if a.selftest:
        selftest()
        return
    db = Path((a.database or input("Path to DATABASE folder: ")).strip().strip('"'))
    out = Path(a.output) if a.output else db / "identifiability_output"
    out.mkdir(parents=True, exist_ok=True)
    opt = {"basis": a.basis, "stride": a.stride, "pool": a.pool, "reps": a.reps,
           "noise": a.noise, "kmax": a.kmax, "twins": a.twins, "seed": a.seed,
           "m_list": [] if a.no_curves else [int(v) for v in a.m_list.split(",")],
           "lam_rels": [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1]}
    items = discover(db)
    names = list(items)[:a.max_systems] if a.max_systems else list(items)
    print(f"Systems: {len(names)} | basis {a.basis} | stride {a.stride} | pool {a.pool}")
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(process_system)(s, items[s][0], items[s][1], opt) for s in names)
    twin_rows, curve_rows, log = [], [], []
    for tr, cr, m in res:
        twin_rows += tr
        curve_rows += cr
        log += m
    if log:
        print("\nMessages:\n  " + "\n  ".join(log))
    twins = pd.DataFrame(twin_rows)
    curves = pd.DataFrame(curve_rows)
    twins.drop(columns=["_twin_overlaps"]).to_csv(out / "twin_test.csv", index=False)
    if len(curves):
        curves.to_csv(out / "recovery_curves.csv", index=False)
        per = (curves.groupby(["decoder", "design", "m"])["overlap"]
               .agg(["median", "mean", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)]))
        per.columns = ["median", "mean", "q25", "q75"]
        per.reset_index().to_csv(out / "recovery_summary.csv", index=False)
    report(twins, curves)
    make_figures(curves, twins, out)
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()