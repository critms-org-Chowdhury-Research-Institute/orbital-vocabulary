#!/usr/bin/env python3
"""
File readers shared by the analysis scripts.

The database holds one folder per system with
    index.json      records ha, hb, la, lb (energies and file names)
    *.grid.npz      signed orbital on a regular grid
    *.cub           Gaussian cube file (atom positions and grid definition)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

BOHR = 0.529177210903  # Angstrom per Bohr
ORBITAL_KEYS = ("ha", "hb", "la", "lb")
GRID_ARRAY_KEYS = ("psi", "density", "rho", "data", "values", "grid")

METALS = {"Fe": 26, "Co": 27, "Ru": 44, "Rh": 45, "Os": 76, "Ir": 77}
HALOGENS = {"Cl": 17, "Br": 35, "I": 53}
ELEMENT_Z = {**METALS, **HALOGENS}

NAME_RE = re.compile(r"([A-Z][a-z]?)(\d+)([A-Z][a-z]?)(\d+)")


def parse_system(name: str):
    """'Ir4I9' -> ('Ir', 4, 'I', 9); None if the name does not follow the pattern."""
    m = NAME_RE.search(str(name))
    if not m:
        return None
    tm, nm, x, nx = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    if tm not in METALS or x not in HALOGENS:
        return None
    return tm, nm, x, nx


def composition_features(system: str) -> dict:
    """Metal, halogen, atom counts and family label of a system name; {} if not parsable."""
    parsed = parse_system(system)
    if parsed is None:
        return {}
    tm, nm, x, nx = parsed
    return {"tm": tm, "halogen": x, "n_metal": nm, "n_halogen": nx, "family": f"M{nm}X{nx}"}


def read_cube_header(path: Path) -> dict:
    """Atoms and grid definition from the header of a Gaussian cube file (in Bohr)."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        fh.readline()
        fh.readline()
        p = fh.readline().split()
        natoms = abs(int(p[0]))
        origin = np.array(p[1:4], dtype=float)
        shape, vecs, neg = [], [], False
        for _ in range(3):
            q = fh.readline().split()
            n = int(q[0])
            neg = neg or n < 0
            shape.append(abs(n))
            vecs.append([float(v) for v in q[1:4]])
        scale = (1.0 / BOHR) if neg else 1.0  # negative counts mean Angstrom
        Z, xyz = [], []
        for _ in range(natoms):
            q = fh.readline().split()
            Z.append(int(q[0]))
            xyz.append([float(v) for v in q[2:5]])
    return {
        "Z": np.array(Z, dtype=int),
        "xyz": np.array(xyz) * scale,
        "origin": origin * scale,
        "shape": tuple(shape),
        "vectors": np.array(vecs) * scale,
    }


def resolve_cube(rec: dict, idx_dir: Path, key: str):
    """Path of the cube file of one orbital record, or None."""
    cands = []
    src = (rec.get("metadata") or {}).get("source_cube")
    if src:
        cands.append(Path(str(src).replace("\\", "/")))
        cands.append(idx_dir / Path(str(src).replace("\\", "/")).name)
    cands += [idx_dir / f"{key}.cub", idx_dir / f"{key}.cube"]
    for c in cands:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    found = sorted(idx_dir.glob(f"{key}.*cub*"))
    return found[0] if found else None


def resolve_npz(rec: dict, idx_dir: Path, key: str):
    """Path of the grid file of one orbital record, or None."""
    name = rec.get("npz_file") or f"{key}.grid.npz"
    for c in (idx_dir / name, idx_dir.parent / name, idx_dir / f"{key}.grid.npz"):
        if c.is_file():
            return c
    return None


def load_grid(npz_path: Path):
    """Return (array, array_key, npz_meta); array_key 'psi' means a signed orbital."""
    with np.load(npz_path, allow_pickle=False) as z:
        key = next((k for k in GRID_ARRAY_KEYS if k in z.files), None)
        if key is None:
            cand = [k for k in z.files if k not in
                    {"shape", "origin", "voxel_x", "voxel_y", "voxel_z", "dv"}]
            if len(cand) != 1:
                raise ValueError(f"Cannot identify grid array in {z.files}")
            key = cand[0]
        arr = np.asarray(z[key], dtype=float)
        if arr.ndim != 3 and "shape" in z.files:
            arr = arr.reshape(tuple(int(s) for s in np.asarray(z["shape"]).ravel()))
        if arr.ndim != 3:
            raise ValueError(f"Expected 3-D grid, got {arr.shape}")
        meta = {}
        for k in ("origin", "voxel_x", "voxel_y", "voxel_z"):
            if k in z.files:
                meta[k] = np.asarray(z[k], dtype=float).ravel()
    return arr, key, meta


def grid_axes(shape, origin, vx, vy, vz):
    """Axes and volume element of an axis-aligned grid."""
    M = np.vstack([vx, vy, vz])
    off = M - np.diag(np.diag(M))
    if np.max(np.abs(off)) > 1e-8 * max(1.0, np.max(np.abs(M))):
        raise ValueError("Grid is not axis aligned; orthogonal axes are required.")
    nx, ny, nz = shape
    xs = origin[0] + np.arange(nx) * vx[0]
    ys = origin[1] + np.arange(ny) * vy[1]
    zs = origin[2] + np.arange(nz) * vz[2]
    dv = abs(vx[0] * vy[1] * vz[2])
    return xs, ys, zs, dv


def discover(database: Path):
    """{system: (records, folder)} for every index.json under the database folder."""
    items = {}
    for idx in sorted(Path(database).rglob("index.json")):
        try:
            data = json.loads(idx.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: cannot read {idx}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        recs = {k: data[k] for k in ORBITAL_KEYS if isinstance(data.get(k), dict)}
        if not recs:
            continue
        first = next(iter(recs.values()))
        system = (first.get("system") or (first.get("metadata") or {}).get("system")
                  or idx.parent.name)
        items[str(system)] = (recs, idx.parent)
    return items
