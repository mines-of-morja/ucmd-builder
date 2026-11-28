"""Add X–H bond constraints to an existing system package (`ucmd-build constrain`).

spec/system-package.md §3: "Run protocols may add more constraints (e.g. all bonds to H)". This
is a **model change** (the bond's stretch is frozen at r0), so it is an explicit step on a
package, never a build default.

- Every bond with exactly one hydrogen gets a constraint of length r0 (its harmonic `r0_nm`).
  The bond itself stays: it defines the connectivity and exclusions (§3), and at r0 its energy
  and force are zero.
- Each such hydrogen is moved along its bond (minimum image) onto r0, so the package satisfies
  its constraints exactly; no other atom moves. The engine's start check allows corrections of
  up to 1 % of a length (E2.5 §2), while thermal C–H stretches are about 3 %.
- Refused rather than guessed: a package with velocities (they would not satisfy the
  constraints), a bond form other than harmonic, a hydrogen with two bonds, a bond between two
  hydrogens.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .package import _save, validate


class ConstrainError(ValueError):
    """The package cannot be constrained as asked."""


@dataclass(frozen=True)
class ConstrainReport:
    added: int  # constraints added, counted over all molecules (instances)
    per_type: dict[str, int]  # constraints added per molecule type
    largest_shift_nm: float  # largest move of one hydrogen coordinate


def _h_bonds(name: str, mt: dict) -> list[tuple[int, int, int, float]]:
    """(i, j, hydrogen, r0) of every X–H bond i-j of one molecule type, in the bond's order."""
    atoms = mt["atoms"]
    is_h = [a.get("element") == "H" for a in atoms]
    degree = [0] * len(atoms)
    for b in mt["bonds"]:
        for k in b["atoms"]:
            degree[k] += 1
    out = []
    for b in mt["bonds"]:
        i, j = b["atoms"]
        if is_h[i] and is_h[j]:
            raise ConstrainError(f"{name}: bond {i}-{j} joins two hydrogens; not supported")
        if not (is_h[i] or is_h[j]):
            continue
        h = j if is_h[j] else i
        if degree[h] != 1:
            raise ConstrainError(
                f"{name}: hydrogen {h} has two bonds or more; the projection would be ambiguous"
            )
        if b.get("form") != "harmonic" or "r0_nm" not in b.get("params", {}):
            raise ConstrainError(
                f"{name}: bond {i}-{j} is not harmonic with r0_nm; no length to constrain to"
            )
        out.append((i, j, h, float(b["params"]["r0_nm"])))
    return out


def constrain_h_bonds(
    src: Path | str, out: Path | str, *, overwrite: bool = False
) -> ConstrainReport:
    """Write `out`: the package `src` with every X–H bond constrained at r0 (module docstring)."""
    src, out = Path(src), Path(out)
    if (src / "velocities.npy").exists():
        raise ConstrainError(
            f"{src} has velocities.npy; constrain a package without velocities "
            "(generate them in the run)"
        )
    if out.exists() and not overwrite:
        raise ConstrainError(f"{out} exists; use --force to replace it")
    if out.exists() and not (out / "system.json").is_file():
        raise ConstrainError(f"{out} exists and is not a system package; not replacing it")
    doc = json.loads((src / "system.json").read_text(encoding="utf-8"))
    x = np.load(src / "positions.npy").astype(np.float64)
    new = copy.deepcopy(doc)
    cell = np.asarray(doc["cell_nm"], dtype=np.float64) if doc.get("cell_nm") else None
    if cell is not None and np.count_nonzero(cell - np.diag(np.diag(cell))):
        raise ConstrainError("only orthorhombic cells are supported")
    box = None if cell is None else np.diag(cell)
    per_type, todo = {}, {}
    for name, mt in doc["molecule_types"].items():
        have = {tuple(sorted(c["atoms"])) for c in mt.get("constraints", [])}
        bonds = [
            (i, j, h, r0) for i, j, h, r0 in _h_bonds(name, mt) if tuple(sorted((i, j))) not in have
        ]
        todo[name] = bonds
        per_type[name] = len(bonds)
        if bonds:
            new["molecule_types"][name]["constraints"] = mt.get("constraints", []) + [
                {"atoms": [i, j], "length_nm": r0} for i, j, _, r0 in bonds
            ]
    y = x.copy()
    offset, added = 0, 0
    for comp in doc["components"]:
        mt = doc["molecule_types"][comp["molecule_type"]]
        for _ in range(comp["count"]):
            for i, j, h, r0 in todo[comp["molecule_type"]]:
                xi = j if h == i else i
                d = x[offset + h] - x[offset + xi]
                if box is not None:
                    d = d - box * np.round(d / box)
                length = float(np.linalg.norm(d))
                y[offset + h] = x[offset + h] + (r0 - length) * d / length
                added += 1
            offset += len(mt["atoms"])
    if added:
        prov = new.setdefault("provenance", {})
        note = (
            f"X-H bonds constrained at r0 ({added} constraints; hydrogens moved along their "
            f"bonds by at most {float(np.abs(y - x).max()):.3g} nm) by ucmd-build constrain, "
            f"from {src.name}"
        )
        prov["notes"] = f"{prov['notes']}; {note}" if prov.get("notes") else note
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    tmp.chmod(0o777 & ~umask)
    try:
        (tmp / "system.json").write_text(
            json.dumps(new, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        _save(tmp / "positions.npy", y)
        validate(tmp)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return ConstrainReport(added, per_type, float(np.abs(y - x).max()) if len(x) else 0.0)
