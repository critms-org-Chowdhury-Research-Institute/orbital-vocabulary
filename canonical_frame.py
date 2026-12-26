#!/usr/bin/env python3
"""
Canonical frame, atom slots, parities and orbital gauge.

The structures are single-atom-thick planar flakes: halogens on the vertices of a square or
rectangular grid and metals at the centres of its plaquettes,
    square     M_(n^2)      X_((n+1)^2)       TM4X9    point group D4h
    rectangle  M_(n(n+1))   X_((n+1)(n+2))    TM6X12   point group D2h

Steps
    1. Frame      z is the plane normal.  For the rectangle x is the long axis; for the square the
                  in-plane axes come from the 4-fold harmonic of the atom positions.
    2. Slots      every atom gets a lattice slot (role, row, column), so slot i is the same
                  structural site in every system of a family.
    3. Group      the lattice point group acts on the code exactly (slot permutation and local
                  rotation of the l <= 2 harmonics).
    4. Parities   z-parity (sigma/pi), mirror parities in x and y, and the x<->y swap for the square.
                  An orbital that is not an eigenvector of an operation is flagged.
    5. Gauge      one consensus orientation and sign per (family, orbital key).
    6. Ladder     leave-one-out error of the family-mean code after each step.
    7. Stability  atom positions are perturbed and the change of the canonical code is measured.

Input    orbital_code_output/code_<basis>_<system>.npz
Output   lattice_report.csv, orbital_gauge.csv, ladder.csv, ladder_by_class.csv, frame_noise.csv,
         canonical_<family>_<key>.npz, canonical_ladder.png

Usage    python canonical_frame.py --selftest
         python canonical_frame.py --codes orbital_code_output --basis medium --output canonical_output
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from orbital_code_ceiling import solid_harmonics, design_matrix
from orbital_io import composition_features

HALOGEN_Z = {9, 17, 35, 53, 85}
ODD_IN_Z = [2, 5, 6]          # z, yz, xz inside the 9 functions of one (atom, exponent)

# ----------------------------------------------------------------------------------
# Local rotation of the l<=2 real solid harmonics
# ----------------------------------------------------------------------------------
_rng0 = np.random.default_rng(12345)
_S0_PTS = _rng0.normal(size=(40, 3))
_S0_PINV = np.linalg.pinv(solid_harmonics(*_S0_PTS.T))


def local_rotation_matrix(R):
    """M (9x9, orthogonal) with phi_k(R^T d) = sum_j M_kj phi_j(d); valid for improper R too."""
    S1 = solid_harmonics(*(_S0_PTS @ R).T)
    return (_S0_PINV @ S1).T


def transform_code(C4, R, order):
    """C4 (N,E,9,K).  Rotate the orbital by R (x -> R x, psi'(r) = psi(R^T r)) and re-index the
    atoms: slot s of the result holds atom order[s].  Norm of the code is preserved exactly."""
    M = local_rotation_matrix(R)
    return np.einsum("aekn,kj->aejn", C4, M)[order]


# ----------------------------------------------------------------------------------
# Lattice description, frame, slots
# ----------------------------------------------------------------------------------
def lattice_spec(n_metal, n_hal):
    for n in range(1, 12):
        if n * n == n_metal and (n + 1) ** 2 == n_hal:
            return dict(kind="square", n=n, m_rows=n, m_cols=n, x_rows=n + 1, x_cols=n + 1)
        if n * (n + 1) == n_metal and (n + 1) * (n + 2) == n_hal:
            return dict(kind="rect", n=n, m_rows=n, m_cols=n + 1, x_rows=n + 1, x_cols=n + 2)
    raise ValueError(f"{n_metal} metals / {n_hal} halogens do not follow the lattice rule")


def role_of(Z):
    return np.array([1 if int(z) in HALOGEN_Z else 0 for z in Z])


def _orient(v, refs):
    for r in refs:
        d = float(v @ r)
        if abs(d) > 1e-8:
            return v if d > 0 else -v
    return v


def lattice_frame(xyz, spec):
    """Rows of R are the canonical axes expressed in the input frame: x_can = R (x - c)."""
    c = xyz.mean(axis=0)
    d = xyz - c
    w, V = np.linalg.eigh(d.T @ d)                    # ascending second moments
    ex0, ey0, ez0 = np.eye(3)
    n3 = _orient(V[:, 0], (ez0, ey0, ex0))
    a = ex0 - (ex0 @ n3) * n3
    if np.linalg.norm(a) < 1e-3:
        a = ey0 - (ey0 @ n3) * n3
    u1 = a / np.linalg.norm(a)
    u2 = np.cross(n3, u1)
    p, q = d @ u1, d @ u2
    if spec["kind"] == "rect":
        phi = 0.5 * np.arctan2(2 * np.sum(p * q), np.sum(p * p) - np.sum(q * q))
        th, strength = phi, np.nan
    else:
        s4 = np.sum((p + 1j * q) ** 4)
        th = (np.angle(s4) - np.pi) / 4.0
        th = (th + np.pi / 4) % (np.pi / 2) - np.pi / 4
        strength = float(abs(s4) / np.sum((p * p + q * q) ** 2))
    ex = np.cos(th) * u1 + np.sin(th) * u2
    if spec["kind"] == "rect":                       # +-long axis: make its largest native component positive
        ex = ex * (1.0 if ex[np.argmax(np.abs(ex))] > 0 else -1.0)
    ey = np.cross(n3, ex)
    R = np.stack([ex, ey, n3])
    cut = 45.0 - abs((np.degrees(th) + 45.0) % 90.0 - 45.0)      # 45 = lattice axes along the native axes; 0 = on a branch cut
    info = dict(aniso=float((w[2] - w[1]) / w[2]), planarity=float(w[0] / w[2]),
                theta_deg=float(np.degrees(th)), cut_dist_deg=float(cut), s4_strength=strength)
    return R, c, info


def lattice_order(pos, role, spec):
    """order[s] = atom index in slot s.  Slots: metals first, then halogens; rows by y, columns by x."""
    order, diag = [], dict(row_gap_ratio=np.inf, row_spread=0.0, col_spread=0.0, a=np.nan)
    for r, (nrow, ncol) in ((0, (spec["m_rows"], spec["m_cols"])), (1, (spec["x_rows"], spec["x_cols"]))):
        idx = np.where(role == r)[0]
        if len(idx) != nrow * ncol:
            raise ValueError("atom counts do not match the lattice")
        idx = idx[np.argsort(pos[idx, 1], kind="stable")]
        gaps = np.diff(pos[idx, 1])
        bnd = [i * ncol - 1 for i in range(1, nrow)]
        if bnd:
            within = np.ones(len(gaps), bool)
            within[bnd] = False
            wmax = gaps[within].max() if within.any() else 0.0
            diag["row_gap_ratio"] = min(diag["row_gap_ratio"], float(gaps[bnd].min() / max(wmax, 1e-12)))
        rows = [idx[i * ncol:(i + 1) * ncol] for i in range(nrow)]
        rows = [ri[np.argsort(pos[ri, 0], kind="stable")] for ri in rows]
        diag["row_spread"] = max(diag["row_spread"], max(float(pos[ri, 1].std()) for ri in rows))
        diag["col_spread"] = max(diag["col_spread"], float(np.array([pos[ri, 0] for ri in rows]).std(axis=0).max()))
        if r == 1:
            xs = pos[np.concatenate(rows), 0]
            diag["a"] = float((xs.max() - xs.min()) / max(ncol - 1, 1))
        order.extend(np.concatenate(rows))
    return np.array(order), diag


def group_ops(kind):
    """All orthogonal operations of D2h (8) or D4h (16) in the canonical frame; identity first."""
    if kind == "rect":
        in_plane = [np.diag([sx, sy]) for sx in (1, -1) for sy in (1, -1)]
    else:
        in_plane = [np.array(m, float) for m in
                    ([[1, 0], [0, 1]], [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]],
                     [[0, 1], [1, 0]], [[0, -1], [1, 0]], [[0, 1], [-1, 0]], [[0, -1], [-1, 0]])]
    ops = []
    for m in in_plane:
        for sz in (1, -1):
            G = np.eye(3)
            G[:2, :2] = m
            G[2, 2] = sz
            ops.append(G)
    k = [i for i, G in enumerate(ops) if np.allclose(G, np.eye(3))][0]
    ops.insert(0, ops.pop(k))
    return ops


def op_name(G):
    names = []
    for i, ax in enumerate("xyz"):
        j = int(np.argmax(np.abs(G[i])))
        names.append(f"{ax}'={'+' if G[i, j] > 0 else '-'}{'xyz'[j]}")
    return ",".join(names)


def _find_op(ops, target):
    for i, G in enumerate(ops):
        if np.allclose(G, target):
            return i
    return None


GENERATORS = {"z": np.diag([1., 1., -1.]), "x": np.diag([-1., 1., 1.]), "y": np.diag([1., -1., 1.]),
              "swap": np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])}


def build_candidates(xyz, role, C4, spec, ops):
    """Orbital codes in the lattice frame under every group operation.  Returns codes (n_ops, d, K),
    positions (n_ops, N, 3) in slot order, slot orders (n_ops, N), frame info, slot diagnostics of the identity."""
    N, E, _, K = C4.shape
    R0, c0, finfo = lattice_frame(xyz, spec)
    pos0 = (xyz - c0) @ R0.T
    codes, poss, orders, diag0 = [], [], [], None
    for i, G in enumerate(ops):
        pos = pos0 @ G.T
        order, dg = lattice_order(pos, role, spec)
        if i == 0:
            diag0 = dg
        codes.append(transform_code(C4, G @ R0, order).reshape(N * E * 9, K))
        poss.append(pos[order])
        orders.append(order)
    return np.stack(codes), np.stack(poss), np.stack(orders), finfo, diag0


# ----------------------------------------------------------------------------------
# Gauge consensus and ladder metrics
# ----------------------------------------------------------------------------------
def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-300)


def consensus_align(Xc, identity_only=False, n_iter=40, n_start=5, seed=0, tie_tol=0.02):
    """Xc (n, K, d): candidate codes (K group operations).  Choose one operation and a sign per sample so
    that all samples agree with a rank-1 consensus.  The identity (geometry-only frame) is kept unless another
    operation improves |cos| by more than tie_tol, so 'frame changed' means the geometry really was not enough.
    Returns choice, sign, ref, aligned cosines."""
    n, K, d = Xc.shape
    X = _unit(Xc)
    allowed = np.array([0]) if identity_only else np.arange(K)
    rng = np.random.default_rng(seed)
    top = lambda M: np.linalg.svd(M, full_matrices=False)[2][0]
    starts = [top(X[:, 0, :])] + [X[i, 0, :] for i in rng.choice(n, size=min(n_start - 1, n), replace=False)]
    best = None
    for ref in starts:
        ch = np.zeros(n, int)
        for _ in range(n_iter):
            sc = X[:, allowed, :] @ ref                               # (n, |allowed|)
            a = np.abs(sc)
            ch_new = allowed[np.argmax(a >= a.max(axis=1, keepdims=True) - tie_tol, axis=1)]   # lowest index within tie_tol of the best
            s = np.sign(np.take_along_axis(sc, np.searchsorted(allowed, ch_new)[:, None], 1)[:, 0])
            s[s == 0] = 1.0
            Xa = X[np.arange(n), ch_new, :] * s[:, None]
            new_ref = top(Xa)
            new_ref = new_ref * np.sign(new_ref @ ref if abs(new_ref @ ref) > 1e-12 else 1.0)
            done = np.array_equal(ch_new, ch) and np.allclose(new_ref, ref, atol=1e-10)
            ch, ref = ch_new, new_ref
            if done:
                break
        sc = X[np.arange(n), ch, :] @ ref
        obj = float(np.sum(np.abs(sc)))
        if best is None or obj > best[0]:
            best = (obj, ch.copy(), ref.copy())
    _, ch, ref = best
    sc = X[np.arange(n), ch, :] @ ref
    s = np.where(sc >= 0, 1.0, -1.0)
    ref = ref * (1.0 if ref[np.argmax(np.abs(ref))] > 0 else -1.0)         # deterministic global sign
    s = np.where(X[np.arange(n), ch, :] @ ref >= 0, 1.0, -1.0)
    cos = np.abs(X[np.arange(n), ch, :] @ ref)
    return ch, s, ref, cos


def loo_mean_error(X):
    """Median over samples of || x_i - mean_{j != i} x_j || for unit-norm rows (error of the family mean)."""
    X = _unit(X)
    n = len(X)
    m = (X.sum(0, keepdims=True) - X) / (n - 1)
    return float(np.median(np.linalg.norm(X - m, axis=1)))


def eff_rank(X, frac=0.95):
    s = np.linalg.svd(_unit(X), compute_uv=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.argmax(e >= frac) + 1)


# ----------------------------------------------------------------------------------
# Loading and per-system work
# ----------------------------------------------------------------------------------
def load_codes(code_dir, basis):
    out, skipped = [], []
    for f in sorted(Path(code_dir).glob(f"code_{basis}_*.npz")):
        name = f.stem[len(f"code_{basis}_"):]
        with np.load(f, allow_pickle=True) as d:
            d = {k: d[k] for k in d.files}
        cf = composition_features(name)
        if not cf:
            skipped.append(f"{name}: name not parsable")
            continue
        Z = np.asarray(d["Z"]).astype(int)
        role = role_of(Z)
        try:
            spec = lattice_spec(int((role == 0).sum()), int((role == 1).sum()))
        except ValueError as exc:
            skipped.append(f"{name}: {exc}")
            continue
        out.append(dict(name=name, xyz=np.asarray(d["xyz"], float), Z=Z, role=role, spec=spec,
                        C=np.asarray(d["C"], float), keys=[str(k) for k in d["orbitals"]],
                        exps=np.asarray(d["exps"], float), family=cf["family"], tm=cf["tm"],
                        halogen=cf["halogen"]))
    return out, skipped


def process_system(sd, ops_by_kind):
    N, E = len(sd["xyz"]), len(sd["exps"])
    K = sd["C"].shape[1]
    C4 = sd["C"].reshape(N, E, 9, K)
    codes, poss, orders, finfo, diag = build_candidates(sd["xyz"], sd["role"], C4, sd["spec"], ops_by_kind[sd["spec"]["kind"]])
    nrm0 = np.linalg.norm(sd["C"], axis=0)
    nrm_dev = float(np.max(np.abs(np.linalg.norm(codes, axis=1) - nrm0[None, :]) / nrm0[None, :]))
    ops = ops_by_kind[sd["spec"]["kind"]]
    geo = {}
    for nm in ("x", "y", "swap"):
        i = _find_op(ops, GENERATORS[nm])
        geo[f"geo_rms_{nm}"] = (float(np.sqrt(np.mean(np.sum((poss[i] - poss[0]) ** 2, axis=1))) / diag["a"])
                                if i is not None else np.nan)
    return dict(codes=codes, poss=poss, orders=orders, finfo=finfo, diag=diag, norm_dev=nrm_dev, d=N * E * 9, geo=geo)


def parity_info(cand_k, ops, kind, tol):
    """cand_k (n_ops, d) codes of ONE orbital.  Eigen-parities under the generators."""
    c0 = cand_k[0] / np.linalg.norm(cand_k[0])
    out = {}
    names = ["z", "x", "y"] + (["swap"] if kind == "square" else [])
    for nm in names:
        i = _find_op(ops, GENERATORS[nm])
        cg = cand_k[i] / np.linalg.norm(cand_k[i])
        s = 1.0 if c0 @ cg >= 0 else -1.0
        r = float(np.linalg.norm(c0 - s * cg))
        out[f"r_{nm}"] = r
        out[f"p_{nm}"] = int(s) if r < tol else 0
    d9 = c0.reshape(-1, 9)
    out["f_odd"] = float(np.sum(d9[:, ODD_IN_Z] ** 2))
    sym = lambda v: {1: "+", -1: "-", 0: "?"}[v]
    out["signature"] = "".join(sym(out[f"p_{n}"]) for n in names)
    return out


# ----------------------------------------------------------------------------------
# Geometry-noise stability (positions perturbed, code unchanged)
# ----------------------------------------------------------------------------------
def noise_test(sd, ops, sigmas, trials, rng):
    N, E = len(sd["xyz"]), len(sd["exps"])
    K = sd["C"].shape[1]
    C4 = sd["C"].reshape(N, E, 9, K)
    spec = sd["spec"]

    def default_code(xyz):
        R0, c0, _ = lattice_frame(xyz, spec)
        pos = (xyz - c0) @ R0.T
        order, _ = lattice_order(pos, sd["role"], spec)
        return transform_code(C4, R0, order).reshape(N * E * 9, K), order

    ref, ord_ref = default_code(sd["xyz"])
    rows = []
    for sg in sigmas:
        diffs, same = [], 0
        for _ in range(trials):
            cn, od = default_code(sd["xyz"] + rng.normal(scale=sg, size=sd["xyz"].shape))
            same += int(np.array_equal(od, ord_ref))
            for k in range(K):
                a, b = ref[:, k] / np.linalg.norm(ref[:, k]), cn[:, k] / np.linalg.norm(cn[:, k])
                diffs.append(min(np.linalg.norm(a - b), np.linalg.norm(a + b)))
        rows.append(dict(system=sd["name"], sigma_bohr=sg, slot_order_same=same / trials,
                         code_change_median=float(np.median(diffs)), code_change_max=float(np.max(diffs))))
    return rows


# ----------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------
def run(code_dir, basis, out_dir, sym_tol=0.30, noise_sigmas=(0.01, 0.05, 0.10), noise_trials=10,
        seed=0, make_figure=True, verbose=True):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    systems, skipped = load_codes(code_dir, basis)
    if verbose:
        print(f"[load] {len(systems)} systems from {code_dir} (basis={basis}); skipped: {len(skipped)}")
        for s in skipped:
            print("   skipped:", s)
    if not systems:
        raise SystemExit("no usable systems")
    ops_by_kind = {k: group_ops(k) for k in ("square", "rect")}
    res = {sd["name"]: process_system(sd, ops_by_kind) for sd in systems}

    # ---- lattice report
    lat_rows = []
    for sd in systems:
        r = res[sd["name"]]
        lat_rows.append(dict(system=sd["name"], family=sd["family"], kind=sd["spec"]["kind"], **r["finfo"],
                             **{k: r["diag"][k] for k in ("row_gap_ratio", "row_spread", "col_spread", "a")},
                             row_spread_rel=r["diag"]["row_spread"] / r["diag"]["a"],
                             col_spread_rel=r["diag"]["col_spread"] / r["diag"]["a"],
                             max_norm_dev=r["norm_dev"], **r["geo"]))
    lat = pd.DataFrame(lat_rows)
    lat.to_csv(out_dir / "lattice_report.csv", index=False)

    # ---- per family / orbital key
    gauge_rows, ladder_rows = [], []
    class_items = {}
    for fam in sorted({sd["family"] for sd in systems}):
        fs = [sd for sd in systems if sd["family"] == fam]
        kind = fs[0]["spec"]["kind"]
        ops = ops_by_kind[kind]
        for key in sorted({k for sd in fs for k in sd["keys"]}):
            members = [(sd, sd["keys"].index(key)) for sd in fs if key in sd["keys"]]
            if len(members) < 4:
                continue
            Xc = np.stack([res[sd["name"]]["codes"][:, :, j] for sd, j in members])       # (n, n_ops, d)
            raw = np.stack([sd["C"][:, j] for sd, j in members])
            ch, sg, ref, cos = consensus_align(Xc)
            ch0, sg0, ref0, cos0 = consensus_align(Xc, identity_only=True)
            n = len(members)
            Xn = _unit(Xc)
            stage = {
                "S0_raw": _unit(raw),
                "S1_lattice": Xn[:, 0, :],
                "S2_lattice+sign": Xn[np.arange(n), 0, :] * sg0[:, None],
                "S3_lattice+sign+group": Xn[np.arange(n), ch, :] * sg[:, None],
            }
            for sname, X in stage.items():
                ladder_rows.append(dict(family=fam, orbital=key, stage=sname, n=n,
                                        loo_mean_error=loo_mean_error(X), eff_rank95=eff_rank(X)))
            for i, (sd, j) in enumerate(members):
                pi = parity_info(res[sd["name"]]["codes"][:, :, j], ops, kind, sym_tol)
                class_items.setdefault((fam, pi["signature"]), []).append(Xc[i])
                gauge_rows.append(dict(system=sd["name"], family=fam, tm=sd["tm"], halogen=sd["halogen"], orbital=key,
                                       **pi, choice=int(ch[i]), op=op_name(ops[ch[i]]), sign=int(sg[i]),
                                       cos_to_consensus=float(cos[i]), cos_sign_only=float(cos0[i]),
                                       frame_changed=bool(ch[i] != 0)))
            np.savez_compressed(
                out_dir / f"canonical_{fam}_{key}.npz",
                systems=np.array([sd["name"] for sd, _ in members]), tm=np.array([sd["tm"] for sd, _ in members]),
                halogen=np.array([sd["halogen"] for sd, _ in members]),
                C_gauge=(Xc[np.arange(n), ch, :] * sg[:, None]), C_default=Xc[:, 0, :], C_cand=Xc,
                choice=ch, sign=sg, ref=ref, ops=np.stack(ops),
                xyz_gauge=np.stack([res[sd["name"]]["poss"][c] for (sd, _), c in zip(members, ch)]),
                Z_slot=np.stack([sd["Z"][res[sd["name"]]["orders"][0]] for sd, _ in members]),
                exps=members[0][0]["exps"])
    # ---- same analysis inside one symmetry class (orbitals of different irreps are orthogonal by construction)
    cls_rows = []
    for (fam, sig), items in sorted(class_items.items()):
        if len(items) < 4:
            continue
        X = np.stack(items)
        n = len(X)
        Xn = _unit(X)
        ch, sg, _, cos = consensus_align(X)
        ch0, sg0, _, cos0 = consensus_align(X, identity_only=True)
        fin = Xn[np.arange(n), ch, :] * sg[:, None]
        cls_rows.append(dict(family=fam, signature=sig, n=n,
                             loo_lattice=loo_mean_error(Xn[:, 0, :]),
                             loo_sign=loo_mean_error(Xn[np.arange(n), 0, :] * sg0[:, None]),
                             loo_group=loo_mean_error(fin), cos_sign_only=float(cos0.mean()),
                             cos_group=float(cos.mean()), eff_rank95=eff_rank(fin)))
    cls = pd.DataFrame(cls_rows)
    cls.to_csv(out_dir / "ladder_by_class.csv", index=False)
    gauge = pd.DataFrame(gauge_rows)
    ladder = pd.DataFrame(ladder_rows)
    gauge.to_csv(out_dir / "orbital_gauge.csv", index=False)
    ladder.to_csv(out_dir / "ladder.csv", index=False)

    # ---- noise stability
    rng = np.random.default_rng(seed)
    nz = pd.DataFrame([r for sd in systems for r in noise_test(sd, ops_by_kind[sd["spec"]["kind"]],
                                                               noise_sigmas, noise_trials, rng)])
    nz["family"] = nz.system.map({sd["name"]: sd["family"] for sd in systems})
    nz.to_csv(out_dir / "frame_noise.csv", index=False)

    report(lat, gauge, ladder, nz, sym_tol, cls)
    if make_figure:
        try:
            ladder_figure(ladder, out_dir / "canonical_ladder.png")
        except Exception as exc:  # noqa: BLE001
            print("figure skipped:", exc)
    if verbose:
        print(f"[done] {time.time() - t0:.1f} s; files in {out_dir}")
    return lat, gauge, ladder, nz


def report(lat, gauge, ladder, nz, sym_tol, cls=None):
    print("\n==================== CANONICAL FRAME REPORT ====================")
    print("\n-- Lattice recovery (slots) --")
    for fam, g in lat.groupby("family"):
        bad = int((g.row_gap_ratio < 1.5).sum())
        print(f"{fam}: {len(g)} systems | in-plane anisotropy median {g.aniso.median():.4f} "
              f"(min {g.aniso.min():.1e}, max {g.aniso.max():.4f}) | planarity max {g.planarity.max():.1e}")
        print(f"   row-gap ratio min {g.row_gap_ratio.min():.1f} (needs > ~1.5; {bad} systems below) | "
              f"in-row spread/a max {g.row_spread_rel.max():.3f} | in-column spread/a max {g.col_spread_rel.max():.3f}")
        if g.kind.iloc[0] == "square":
            print(f"   4-fold strength of the atom positions: median {g.s4_strength.median():.2f} (ideal TM4X9 lattice: 0.62)")
        print(f"   lattice axes vs native axes: nearest approach to a frame branch cut {g.cut_dist_deg.min():.1f} deg "
              f"({int((g.cut_dist_deg < 5).sum())} systems within 5 deg; those get an arbitrary geometry-only frame, the gauge step repairs it)")
        print(f"   code norm preserved by the transforms: max relative deviation {g.max_norm_dev.max():.1e}")
        for nm in ("x", "y", "swap"):
            c = f"geo_rms_{nm}"
            if g[c].notna().any():
                print(f"   GEOMETRY mirror test ({nm}): rms atom displacement after the mirror, in units of the lattice spacing: "
                      f"median {g[c].median():.3f}, max {g[c].max():.3f}   (0 = exactly symmetric; ~0.5 = no symmetry at all)")
    print("\n-- Orbital symmetry (decoder-free) --")
    for fam, g in gauge.groupby("family"):
        sp = np.where(g.f_odd < 0.05, "sigma", np.where(g.f_odd > 0.95, "pi", "mixed"))
        vc = pd.Series(sp).value_counts().to_dict()
        print(f"{fam}: orbitals found per key {g.orbital.value_counts().sort_index().to_dict()} (expected 18 each)")
        print(f"   sigma/pi/mixed (by odd-in-z fraction <0.05 / >0.95 / between) = {vc.get('sigma', 0)}/{vc.get('pi', 0)}/{vc.get('mixed', 0)} of {len(g)}")
        print("   mirror-parity signatures (z,x,y" + (",swap" if fam.startswith("M4") else "") + "; ? = not an eigenvector):")
        for sig, cnt in g.signature.value_counts().items():
            print(f"      {sig:>6s}: {cnt}")
        print(f"   eigen-residual threshold {sym_tol}; median residual of eigen-assigned ops "
              f"{np.nanmedian(np.concatenate([g.loc[g[f'p_{n}'] != 0, f'r_{n}'].values for n in ['z', 'x', 'y']])):.3f}")
    print("\n-- Gauge: how much of the alignment needs the group? --")
    for fam, g in gauge.groupby("family"):
        print(f"{fam}: frame changed for {int(g.frame_changed.sum())}/{len(g)} orbitals | mean |cos| to consensus: "
              f"sign only {g.cos_sign_only.mean():.3f}, sign+group {g.cos_to_consensus.mean():.3f}")
    print("\n-- Ladder: leave-one-out error of the family-mean predictor (unit-norm codes; ~1 = no better than zero) --")
    pv = ladder.pivot_table(index=["family", "orbital"], columns="stage", values="loo_mean_error")
    print(pv[[c for c in ["S0_raw", "S1_lattice", "S2_lattice+sign", "S3_lattice+sign+group"] if c in pv.columns]].round(3).to_string())
    print("   effective rank (components for 95 % of the variance), raw -> final:")
    rk = ladder.pivot_table(index=["family", "orbital"], columns="stage", values="eff_rank95")
    print(rk[["S0_raw", "S3_lattice+sign+group"]].to_string())
    if cls is not None and len(cls):
        print("\n-- Same ladder INSIDE one symmetry class (family, signature); classes with >= 4 orbitals, all four orbital keys pooled --")
        print(cls.round(3).to_string(index=False))
    print("\n-- Frame stability under position noise (code unchanged; 0 = identical canonical code) --")
    g = nz.groupby(["family", "sigma_bohr"]).agg(slot_same=("slot_order_same", "mean"),
                                               change_median=("code_change_median", "median"),
                                               change_max=("code_change_max", "max"))
    print(g.round(3).to_string())
    print("========================================================\n")


def ladder_figure(ladder, path):
    """One panel per family; one line per orbital.  y = leave-one-out error of the family-mean predictor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stages = ["S0_raw", "S1_lattice", "S2_lattice+sign", "S3_lattice+sign+group"]
    labels = ["raw\n(as saved)", "lattice\nslots", "+ sign", "+ group\noperation"]
    style = {"ha": ("#0072B2", "o"), "hb": ("#E69F00", "s"), "la": ("#009E73", "^"), "lb": ("#D55E00", "D")}
    fams = sorted(ladder.family.unique())
    fig, axes = plt.subplots(1, len(fams), figsize=(5.2 * len(fams), 4.3), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        g = ladder[ladder.family == fam]
        for key, gk in g.groupby("orbital"):
            col, mk = style.get(key, ("#555555", "o"))
            y = [gk[gk.stage == s_].loo_mean_error.iloc[0] for s_ in stages]
            ax.plot(range(4), y, marker=mk, color=col, lw=2, ms=7, label=key)
        ax.set_title(fam, fontsize=12)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("error of the family-mean predictor\n(leave-one-out, unit-norm codes)")
    axes[0][0].legend(title="orbital", frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Self-test on synthetic flakes with a known answer
# ----------------------------------------------------------------------------------
def _ideal_positions(spec, a):
    def grid(r, c):
        ys = (np.arange(r) - (r - 1) / 2) * a
        xs = (np.arange(c) - (c - 1) / 2) * a
        X, Y = np.meshgrid(xs, ys)
        return np.c_[X.ravel(), Y.ravel(), np.zeros(r * c)]
    return np.vstack([grid(spec["m_rows"], spec["m_cols"]), grid(spec["x_rows"], spec["x_cols"])])


def _rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _project(base4, ops, role, spec, ideal, weight):
    acc = np.zeros_like(base4)
    for G in ops:
        pos = ideal @ G.T
        order, _ = lattice_order(pos, role, spec)
        acc += weight(G) * transform_code(base4[..., None], G, order)[..., 0]
    return acc / len(ops)


def make_synthetic(root, basis="medium", seed=0, noise=0.10, distort=1.0, chem=0.0):
    """36 systems.  Canonical-frame truth is stored; the saved files are scrambled by a random rotation,
    translation, atom permutation and sign.  Returns {system: truth dict}."""
    rng = np.random.default_rng(seed)
    exps = np.array([0.08, 0.25, 0.8, 2.5])
    truth = {}
    Zm = {"Fe": 26, "Co": 27, "Ru": 44, "Rh": 45, "Os": 76, "Ir": 77}
    Zx = {"Cl": 17, "Br": 35, "I": 53}
    keys = ["ha", "hb", "la", "lb"]
    weights = {"ha": lambda G: 1.0, "hb": lambda G: G[2, 2], "la": lambda G: G[0, 0], "lb": None}
    for nm, nx in ((4, 9), (6, 12)):
        spec = lattice_spec(nm, nx)
        role = np.array([0] * nm + [1] * nx)
        ops = group_ops(spec["kind"])
        ideal = _ideal_positions(spec, 1.0)
        N = nm + nx
        base = {k: rng.normal(size=(N, len(exps), 9)) for k in keys}
        sym = {k: (_project(base[k], ops, role, spec, ideal, weights[k]) if weights[k] else base[k]) for k in keys}
        rng2 = np.random.default_rng(seed + 1 + nm)
        base2 = {k: rng2.normal(size=(N, len(exps), 9)) for k in keys}
        sym2 = {k: (_project(base2[k], ops, role, spec, ideal, weights[k]) if weights[k] else base2[k]) for k in keys}
        dcount = {"Fe": 6, "Co": 7, "Ru": 7, "Rh": 8, "Os": 6, "Ir": 7}
        for tm in Zm:
            for x in Zx:
                name = f"{tm}{nm}{x}{nx}"
                a = rng.uniform(4.0, 5.2)
                pos = _ideal_positions(spec, a)
                if spec["kind"] == "square":
                    pos[:, 0] *= 1 + rng.uniform(0, 0.03) * distort
                pos[:, :2] += rng.normal(scale=0.03 * a * distort, size=(N, 2))
                pos[:, 2] += rng.normal(scale=0.005 * a * distort, size=N)
                tdc = dcount[tm] - 7.0
                mix = {k: sym[k] / np.linalg.norm(sym[k]) + chem * tdc * sym2[k] / np.linalg.norm(sym2[k]) for k in keys}
                C4 = np.stack([mix[k] / np.linalg.norm(mix[k]) + noise * _unit(rng.normal(size=sym[k].size)).reshape(sym[k].shape)
                               for k in keys], axis=-1)
                Z = np.array([Zm[tm]] * nm + [Zx[x]] * nx)
                R, t, perm, sgn = _rand_rot(rng), rng.normal(size=3) * 3, rng.permutation(N), rng.choice([-1.0, 1.0], size=len(keys))
                xyz_n = (pos @ R.T + t)[perm]
                C4n = transform_code(C4, R, perm) * sgn
                np.savez_compressed(Path(root) / f"code_{basis}_{name}.npz", C=C4n.reshape(N * len(exps) * 9, len(keys)),
                                    orbitals=np.array(keys), Z=Z[perm], xyz=xyz_n, exps=exps)
                truth[name] = dict(C4=C4, keys=keys, spec=spec, pos=pos, role=role, R=R, perm=perm, sgn=sgn)
    return truth


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
        ok &= bool(cond)

    rng = np.random.default_rng(1)
    # 1. code rotation == rotating the orbital in real space (proper and improper operations)
    exps = np.array([0.3, 1.1])
    atoms = rng.normal(size=(3, 3))
    C4 = rng.normal(size=(3, 2, 9, 1))
    pts = rng.normal(size=(500, 3)) * 1.5
    for label, R in (("proper", _rand_rot(rng)), ("improper", np.diag([1., 1., -1.]) @ _rand_rot(rng))):
        c2 = transform_code(C4, R, np.arange(3)).reshape(-1)
        lhs = design_matrix(pts, atoms @ R.T, exps) @ c2
        rhs = design_matrix(pts @ R, atoms, exps) @ C4.reshape(-1)
        check(f"real-space rotation of the code ({label})", np.max(np.abs(lhs - rhs)) < 1e-9, f"max err {np.max(np.abs(lhs - rhs)):.1e}")
    M = local_rotation_matrix(_rand_rot(rng))
    check("local rotation matrix is orthogonal", np.allclose(M @ M.T, np.eye(9), atol=1e-10))

    # 2. lattice rule
    check("lattice rule", lattice_spec(4, 9)["kind"] == "square" and lattice_spec(6, 12)["kind"] == "rect"
          and lattice_spec(9, 16)["n"] == 3)

    # 3. exact recovery on undistorted flakes, bounded on distorted ones
    def planted_worst(tmp, truth):
        worst = 0.0
        for name, tr in truth.items():
            d = np.load(tmp / f"code_medium_{name}.npz")
            N, E = len(d["xyz"]), len(d["exps"])
            codes = build_candidates(d["xyz"], role_of(d["Z"]), d["C"].reshape(N, E, 9, -1), tr["spec"], group_ops(tr["spec"]["kind"]))[0]
            for j in range(4):
                t = tr["C4"][..., j].reshape(-1)
                t = t / np.linalg.norm(t)
                best = min(min(np.linalg.norm(c[:, j] / np.linalg.norm(c[:, j]) - sg * t) for c in codes) for sg in (1, -1))
                worst = max(worst, best)
        return worst

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp0:
        tmp0 = Path(tmp0)
        truth0 = make_synthetic(tmp0, distort=0.0, noise=0.0)
        w0 = planted_worst(tmp0, truth0)
        check("undistorted flakes: planted code recovered exactly (slots + frame + sign)", w0 < 1e-8, f"worst {w0:.1e}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        truth = make_synthetic(tmp)
        lat, gauge, ladder, nz = run(tmp, "medium", tmp / "out", noise_trials=3, make_figure=True, verbose=False)
        check("all 36 systems recovered on the lattice", len(lat) == 36 and (lat.row_gap_ratio > 1.5).all(),
              f"min row-gap ratio {lat.row_gap_ratio.min():.1f}")
        check("code norm preserved", lat.max_norm_dev.max() < 1e-12, f"{lat.max_norm_dev.max():.1e}")
        w1 = planted_worst(tmp, truth)
        check("distorted flakes (3 % of a): frame follows the distortion, error stays small", w1 < 0.15,
              f"worst {w1:.3f} (this is the frame-angle noise, not a slot error)")

        # rotation invariance of the candidate set
        worst = 0.0
        for name in list(truth)[:6] + list(truth)[-6:]:
            tr = truth[name]
            d = np.load(tmp / f"code_medium_{name}.npz")
            N, E = len(d["xyz"]), len(d["exps"])
            role = role_of(d["Z"])
            ops = group_ops(tr["spec"]["kind"])
            C4 = d["C"].reshape(N, E, 9, -1)
            R2, p2 = _rand_rot(rng), rng.permutation(N)
            c_a = build_candidates(d["xyz"], role, C4, tr["spec"], ops)[0]
            c_b = build_candidates((d["xyz"] @ R2.T + 5.0)[p2], role[p2], transform_code(C4, R2, p2), tr["spec"], ops)[0]
            for j in range(4):
                a0 = c_a[0][:, j] / np.linalg.norm(c_a[0][:, j])
                best = min(min(np.linalg.norm(a0 - s * c_b[k][:, j] / np.linalg.norm(c_b[k][:, j])) for k in range(len(ops))) for s in (1, -1))
                worst = max(worst, best)
        check("candidate set invariant under a second rotation + permutation", worst < 1e-9, f"worst {worst:.1e}")

        # gauge consensus reproduces the unscrambled structure
        lad = ladder.groupby("stage").loo_mean_error.median()
        check("ladder: raw is unrelated, group alignment is close to the noise floor",
              lad["S0_raw"] > 0.9 and lad["S3_lattice+sign+group"] < 0.45, f"raw {lad['S0_raw']:.2f} -> {lad['S3_lattice+sign+group']:.2f}")
        check("ladder is monotone", lad["S0_raw"] >= lad["S1_lattice"] - 1e-9 and lad["S2_lattice+sign"] >= lad["S3_lattice+sign+group"] - 1e-9)

        # parities detected
        g = gauge
        s_ha = g[g.orbital == "ha"].signature
        s_hb = g[g.orbital == "hb"].signature
        sq_la = g[(g.orbital == "la") & (g.family == "M4X9")].signature
        lb = g[g.orbital == "lb"]
        check("ha (totally symmetric) detected", (s_ha.str[0] == "+").all() and not s_ha.str.contains(r"\?|-").any())
        check("hb (pi-like, odd in z) detected", (s_hb.str[0] == "-").all() and (g[g.orbital == "hb"].f_odd.median() > 0.95))
        check("la in the square family is an E-type member (swap is not an eigen-operation)", (sq_la.str[-1] == "?").all(), f"{sq_la.unique().tolist()}")
        check("lb (unsymmetrised) flagged as not symmetric", (lb.signature.str.contains(r"\?")).all())
        check("frame stability test runs", len(nz) == 36 * 3)
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default="orbital_code_output")
    ap.add_argument("--basis", default="medium")
    ap.add_argument("--output", default="canonical_output")
    ap.add_argument("--sym-tol", type=float, default=0.30, help="eigen-residual threshold for a parity")
    ap.add_argument("--noise-sigmas", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    ap.add_argument("--noise-trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    run(a.codes, a.basis, a.output, a.sym_tol, tuple(a.noise_sigmas), a.noise_trials, a.seed, not a.no_figure)


if __name__ == "__main__":
    main()
