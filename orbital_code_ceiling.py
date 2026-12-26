#!/usr/bin/env python3
"""
Atom-centred orbital code and its reconstruction ceiling.

Each signed orbital grid (ha, hb, la, lb of every system) is expanded by linear least squares in
atom-centred functions

    phi_{a,e,lm}(r) = N(alpha_e, l) * S_lm(r - R_a) * exp(-alpha_e |r - R_a|^2)

with real solid harmonics S_lm (l <= 2) and even-tempered Gaussian exponents alpha_e.  The
coefficient vector is the orbital code.  Decoding is exact synthesis, psi = sum_k c_k phi_k.

Reported: overlap and relative L2 error between the DFT orbital and its code (the ceiling that any
downstream model can reach) for several basis sizes, a frame diagnostic of the nuclear geometry,
and rotation-invariant block norms of the code.

Input    DATABASE/<system>/index.json, *.grid.npz, *.cub
Output   code_<basis>_<system>.npz, reconstruction_ceiling.csv, invariant_codes.csv,
         frame_diagnostic.csv, reconstruction_ceiling.png

Usage    python orbital_code_ceiling.py --selftest
         python orbital_code_ceiling.py --database DB --output orbital_code_output --basis medium
         python orbital_code_ceiling.py --database DB --output out_large --basis large --stride 1
"""

from __future__ import annotations

import argparse
import sys
import warnings
from math import gamma
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import solve as la_solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orbital_io import (  # noqa: E402
    ELEMENT_Z, ORBITAL_KEYS, composition_features, discover, grid_axes,
    load_grid, parse_system, read_cube_header, resolve_cube, resolve_npz,
)

# ------------------------------------------------------------
# Basis definition
# ------------------------------------------------------------
BASIS_SETS = {
    "small": [0.15, 0.5, 1.6],
    "medium": [0.08, 0.25, 0.8, 2.5],
    "large": [0.05, 0.15, 0.4, 1.1, 3.0, 8.0],
}
L_OF_FUNC = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])  # order within one (atom, exponent)
L_SLICES = {0: slice(0, 1), 1: slice(1, 4), 2: slice(4, 9)}

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2A = 1.0925484305920792
C2B = 0.31539156525252005
C2C = 0.5462742152960396


def solid_harmonics(x, y, z):
    """r^l * real Y_lm for l = 0,1,2 (9 functions, no division by r)."""
    r2 = x * x + y * y + z * z
    return np.stack([
        np.full_like(x, C0),
        C1 * y, C1 * z, C1 * x,
        C2A * x * y, C2A * y * z, C2A * x * z,
        C2B * (3 * z * z - r2), C2C * (x * x - y * y),
    ], axis=-1)


def radial_norms(alpha):
    """Normalisation so that each basis function has unit L2 norm in space."""
    return np.array([np.sqrt(2.0 * (2.0 * alpha) ** (l + 1.5) / gamma(l + 1.5))
                     for l in L_OF_FUNC])


def design_matrix(pts, atoms_xyz, exps, R=None):
    """Basis functions evaluated at pts. R rotates the local harmonic axes."""
    R = np.eye(3) if R is None else R
    nb_atom = len(exps) * 9
    phi = np.empty((len(pts), len(atoms_xyz) * nb_atom))
    nrm = [radial_norms(a) for a in exps]
    for ia, a in enumerate(atoms_xyz):
        d = (pts - a) @ R
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        S = solid_harmonics(x, y, z)
        r2 = x * x + y * y + z * z
        col = ia * nb_atom
        for ie, al in enumerate(exps):
            phi[:, col:col + 9] = S * (np.exp(-al * r2)[:, None] * nrm[ie][None, :])
            col += 9
    return phi


def grid_chunks(xs, ys, zs, chunk_points=60000):
    ny, nz = len(ys), len(zs)
    step = max(1, chunk_points // (ny * nz))
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    yz = np.stack([Y.ravel(), Z.ravel()], axis=1)
    for i0 in range(0, len(xs), step):
        xc = xs[i0:i0 + step]
        pts = np.empty((len(xc) * len(yz), 3))
        pts[:, 0] = np.repeat(xc, len(yz))
        pts[:, 1] = np.tile(yz[:, 0], len(xc))
        pts[:, 2] = np.tile(yz[:, 1], len(xc))
        yield i0, len(xc), pts


# ------------------------------------------------------------
# Fit
# ------------------------------------------------------------
def fit_system(psis, xs, ys, zs, dv, atoms_xyz, exps, R=None, lam_rel=1e-10):
    """Least-squares fit of several orbitals on the SAME grid. Single pass."""
    nb = len(atoms_xyz) * len(exps) * 9
    A = np.zeros((nb, nb))
    B = np.zeros((nb, psis.shape[0]))
    pp = np.zeros(psis.shape[0])
    npts = 0
    for i0, nxc, pts in grid_chunks(xs, ys, zs):
        phi = design_matrix(pts, atoms_xyz, exps, R)
        A += phi.T @ phi
        for k in range(psis.shape[0]):
            v = psis[k, i0:i0 + nxc].ravel()
            B[:, k] += phi.T @ v
            pp[k] += v @ v
        npts += len(pts)
    A *= dv
    B *= dv
    pp *= dv
    lam = lam_rel * np.trace(A) / nb
    try:
        C = la_solve(A + lam * np.eye(nb), B, assume_a="pos")
    except Exception:  # noqa: BLE001
        C = np.linalg.lstsq(A + lam * np.eye(nb), B, rcond=None)[0]
    cAc = np.einsum("ik,ij,jk->k", C, A, C)
    cb = np.einsum("ik,ik->k", C, B)
    err2 = np.clip(pp - 2 * cb + cAc, 0.0, None)
    metrics = {
        "overlap": cb / np.sqrt(np.maximum(pp * cAc, 1e-300)),
        "rel_err": np.sqrt(err2 / np.maximum(pp, 1e-300)),
        "norm_ratio": np.sqrt(cAc / np.maximum(pp, 1e-300)),
    }
    ev = np.linalg.eigvalsh(A)
    cond = float(ev[-1] / max(ev[0], 1e-300))
    return C, metrics, cond, npts


def synthesize(C_col, atoms_xyz, exps, xs, ys, zs, R=None):
    """DECODER: rebuild psi on a grid from one coefficient column."""
    out = np.empty((len(xs), len(ys), len(zs)))
    for i0, nxc, pts in grid_chunks(xs, ys, zs):
        out[i0:i0 + nxc] = (design_matrix(pts, atoms_xyz, exps, R) @ C_col
                            ).reshape(nxc, len(ys), len(zs))
    return out


# ------------------------------------------------------------
# Invariants and frames
# ------------------------------------------------------------
def block_norms(c, n_atoms, n_exp):
    """|c| per (atom, exponent, l): invariant under rotation of local axes."""
    c = c.reshape(n_atoms, n_exp, 9)
    out = np.zeros((n_atoms, n_exp, 3))
    for l, sl in L_SLICES.items():
        out[:, :, l] = np.linalg.norm(c[:, :, sl], axis=-1)
    return out


def invariant_vector(norms, is_metal, n_metal_pad, n_hal_pad):
    """Sort atoms within type by total weight; pad to a fixed length."""
    row = {}
    for tag, mask, npad in (("M", is_metal, n_metal_pad), ("X", ~is_metal, n_hal_pad)):
        blk = norms[mask]
        order = np.argsort(-np.linalg.norm(blk.reshape(len(blk), -1), axis=1))
        blk = blk[order]
        for rank in range(npad):
            for ie in range(norms.shape[1]):
                for l in range(3):
                    row[f"{tag}{rank + 1}_e{ie + 1}_l{l}"] = (
                        float(blk[rank, ie, l]) if rank < len(blk) else 0.0)
    return row


def frame_diagnostic(xyz):
    c = xyz.mean(axis=0)
    d = xyz - c
    I = np.sum(d * d) * np.eye(3) - d.T @ d
    ev = np.sort(np.linalg.eigvalsh(I))
    tol = 0.01
    close01 = abs(ev[1] - ev[0]) < tol * ev[2]
    close12 = abs(ev[2] - ev[1]) < tol * ev[2]
    if close01 and close12:
        kind = "spherical_top"
    elif close01 or close12:
        kind = "symmetric_top"
    else:
        kind = "asymmetric_top"
    return {"frame_type": kind, "inertia_ev1": ev[0], "inertia_ev2": ev[1],
            "inertia_ev3": ev[2], "centroid_offset_bohr": float(np.linalg.norm(c))}


# ------------------------------------------------------------
# Per-system worker
# ------------------------------------------------------------
def process_system(system, recs, idx_dir, basis_names, stride, out_dir, export_recon):
    warnings.filterwarnings("ignore")
    parsed = parse_system(system)
    if parsed is None:
        return [], [], None, [f"{system}: name not parsable; skipped"]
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
        return [], [], None, [f"{system}: no cube header; skipped"]
    Z, xyz = header["Z"], header["xyz"]
    is_metal = Z == metal_Z
    frame = {"system": system, **frame_diagnostic(xyz)}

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
            dv_eff = dv * stride ** 3
            psi = psi / np.sqrt(np.sum(psi ** 2) * dv_eff)
            gk = (psi.shape, round(float(xs[0]), 6), round(float(zs[0]), 6))
            groups.setdefault(gk, {"axes": (xs, ys, zs), "dv": dv_eff, "keys": [], "psi": []})
            groups[gk]["keys"].append(key)
            groups[gk]["psi"].append(psi)
        except Exception as exc:  # noqa: BLE001
            msgs.append(f"{system}/{key}: {type(exc).__name__}: {exc}")

    rows, inv_rows = [], []
    comp = composition_features(system)
    for bname in basis_names:
        exps = BASIS_SETS[bname]
        for g in groups.values():
            xs, ys, zs = g["axes"]
            P = np.stack(g["psi"], axis=0)
            C, met, cond, npts = fit_system(P, xs, ys, zs, g["dv"], xyz, exps)
            for k, key in enumerate(g["keys"]):
                rows.append({
                    "system": system, "orbital": key, "basis": bname,
                    "n_basis": C.shape[0], "n_points": npts, "cond": cond,
                    "overlap": float(met["overlap"][k]),
                    "rel_err": float(met["rel_err"][k]),
                    "norm_ratio": float(met["norm_ratio"][k]),
                    "tm": comp.get("tm"), "halogen": comp.get("halogen"),
                    "family": comp.get("family"),
                })
                nrm = block_norms(C[:, k], len(xyz), len(exps))
                inv_rows.append({"system": system, "orbital": key, "basis": bname,
                                 "n_metal": int(is_metal.sum()),
                                 **invariant_vector(nrm, is_metal, 6, 12)})
            np.savez_compressed(out_dir / f"code_{bname}_{system}.npz",
                                C=C, orbitals=np.array(g["keys"]), Z=Z, xyz=xyz,
                                exps=np.array(exps))
            if export_recon and bname == basis_names[-1]:
                for k, key in enumerate(g["keys"]):
                    fit = synthesize(C[:, k], xyz, exps, xs, ys, zs)
                    np.savez_compressed(out_dir / f"recon_{system}_{key}.npz",
                                        psi_true=g["psi"][k], psi_fit=fit,
                                        xs=xs, ys=ys, zs=zs, xyz=xyz, Z=Z)
    return rows, inv_rows, frame, msgs


# ------------------------------------------------------------
# Self-test
# ------------------------------------------------------------
def selftest():
    from numpy.polynomial.legendre import leggauss
    xg, wg = leggauss(40)
    th = np.arccos(xg)
    ph = 2 * np.pi * np.arange(80) / 80
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = (wg[:, None] * (2 * np.pi / 80) * np.ones((1, 80))).ravel()
    x, y, z = (np.sin(TH) * np.cos(PH)).ravel(), (np.sin(TH) * np.sin(PH)).ravel(), np.cos(TH).ravel()
    Y = solid_harmonics(x, y, z)
    G = (Y * W[:, None]).T @ Y
    print("1) Orthonormality of the real harmonics (l=0..2):")
    print(f"   max |Gram - I| = {np.max(np.abs(G - np.eye(9))):.2e}")

    print("2) Rotation invariance of block norms (random rotation of local axes):")
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(5, 3)) * 3.0
    xs = np.linspace(-8, 8, 28)
    psi = np.zeros((1, 28, 28, 28))
    X, Yg, Zg = np.meshgrid(xs, xs, xs, indexing="ij")
    for a in xyz:
        psi[0] += (X - a[0]) * np.exp(-0.5 * ((X - a[0]) ** 2 + (Yg - a[1]) ** 2
                                              + (Zg - a[2]) ** 2)) * rng.normal()
    dv = (xs[1] - xs[0]) ** 3
    psi /= np.sqrt(np.sum(psi ** 2) * dv)
    exps = BASIS_SETS["small"]
    C1, m1, _, _ = fit_system(psi, xs, xs, xs, dv, xyz, exps)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    C2, m2, _, _ = fit_system(psi, xs, xs, xs, dv, xyz, exps, R=q)
    n1 = block_norms(C1[:, 0], 5, len(exps))
    n2 = block_norms(C2[:, 0], 5, len(exps))
    print(f"   overlap (frame 1) = {m1['overlap'][0]:.5f}, (rotated frame) = {m2['overlap'][0]:.5f}")
    print(f"   max |norm1 - norm2| / max|norm| = {np.max(np.abs(n1 - n2)) / n1.max():.2e}")
    print(f"   raw coefficients differ: max |C1 - C2| / max|C| = "
          f"{np.max(np.abs(C1 - C2)) / np.abs(C1).max():.2e}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--database")
    p.add_argument("--output")
    p.add_argument("--basis", default="medium", choices=["small", "medium", "large", "all"])
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--max-systems", type=int, default=0, help="debug: limit systems")
    p.add_argument("--export-recon", type=int, default=0,
                   help="save psi_true/psi_fit for the first N systems (largest basis run)")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()

    if a.selftest:
        selftest()
        return
    db = Path((a.database or input("Path to DATABASE folder: ")).strip().strip('"'))
    out = Path(a.output) if a.output else db / "orbital_code_output"
    out.mkdir(parents=True, exist_ok=True)
    basis_names = ["small", "medium", "large"] if a.basis == "all" else [a.basis]

    items = discover(db)
    names = list(items)
    if a.max_systems:
        names = names[:a.max_systems]
    print(f"Systems: {len(names)} | bases: {basis_names} | stride {a.stride}")
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(process_system)(s, items[s][0], items[s][1], basis_names, a.stride, out,
                                i < a.export_recon)
        for i, s in enumerate(names))

    rows, inv, frames, log = [], [], [], []
    for r, iv, fr, m in res:
        rows += r
        inv += iv
        if fr:
            frames.append(fr)
        log += m
    if log:
        print("\nMessages:\n  " + "\n  ".join(log))
    ceil = pd.DataFrame(rows)
    ceil.to_csv(out / "reconstruction_ceiling.csv", index=False)
    pd.DataFrame(inv).to_csv(out / "invariant_codes.csv", index=False)
    fdf = pd.DataFrame(frames)
    fdf.to_csv(out / "frame_diagnostic.csv", index=False)

    print("\nRECONSTRUCTION CEILING (overlap = 1 is perfect)")
    s = ceil.groupby("basis").agg(n_basis=("n_basis", "first"),
                                  overlap_mean=("overlap", "mean"),
                                  overlap_min=("overlap", "min"),
                                  rel_err_mean=("rel_err", "mean"),
                                  cond_median=("cond", "median"))
    print(s.round(4).to_string())
    last = basis_names[-1]
    c = ceil[ceil.basis == last]
    for col in ("orbital", "halogen", "tm", "family"):
        print(f"\nOverlap by {col} ({last} basis):")
        print(c.groupby(col)["overlap"].agg(["mean", "min"]).round(4).to_string())
    print("\nFRAME DIAGNOSTIC (are canonical axes well defined?)")
    print(fdf["frame_type"].value_counts().to_string())
    print(f"max centroid offset of cube origin: {fdf['centroid_offset_bohr'].max():.2f} Bohr")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        data = [ceil[ceil.basis == b]["overlap"].to_numpy() for b in basis_names]
        ax.boxplot(data)
        ax.set_xticks(range(1, len(basis_names) + 1))
        ax.set_xticklabels([f"{b}\n({ceil[ceil.basis == b]['n_basis'].iloc[0]})"
                            for b in basis_names])
        ax.set_ylabel("overlap <psi|psi_fit> (normalised)")
        ax.set_title("Reconstruction ceiling vs code size")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "reconstruction_ceiling.png", dpi=180)
    except Exception as exc:  # noqa: BLE001
        print("plot failed:", exc)
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()
