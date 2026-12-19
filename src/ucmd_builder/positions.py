"""A package with the positions and cell of another package of the same molecules
(`ucmd-build positions`).

The builder owns the initial system, so this start-state transform lives here, next to
`ucmd-build constrain`. The output is a copy of PACKAGE (its model: topology, charges,
Lennard-Jones, Drude sites, force field) whose positions and cell come from SOURCE. Typical uses:

- **Fixed-charge twin** (C0, UnitcellMD issue #74): no engine minimizes a package with Drude
  particles, so the packed box is minimized as its fixed-charge twin (the same recipe with another
  source: same packing, same bonded terms) and the polarizable package takes the minimized
  positions. The atoms agree one to one: `match="names"`.
- **Another model's equilibrated box** (the pol-chain smoke test): an equilibrated M1 package of the
  same composition. Its molecule types may order their atoms differently (PF6⁻: P first in the
  library template, F first from SMILES), so the atoms are matched per molecule type by element and
  bond graph: `match="graph"`.

What it does not do, and why:

- **Drude particles:** a package holds no Drude positions (spec/system-package.md §5.4, §6); the
  run relaxes them at its start (run-config.md `[drude]`, ADR 0026 choice 8).
- **Velocities:** none are copied, and PACKAGE's are dropped (they would belong to other
  positions); the run generates them.
- **Rescaling:** positions and cell are taken as they are. A box from the end of a run, scaled to
  a mean volume, is made by UnitcellMD's `tools/study/package_from_run.py`, which reads the H5MD
  trajectory (h5py is kept out of the headless builder).

Checks (refused rather than guessed):

- the same components (molecule-type names and counts, in order);
- `match="names"`: atom by atom, the same name, element and mass;
  `match="graph"`: per molecule type, a permutation that keeps elements and bonds (the identity
  if it qualifies);
- after the copy, every bond of PACKAGE (minimum image) lies within `max_bond_deviation_nm` of
  its harmonic r0. This catches a source whose geometry does not belong to the topology. The
  default 0.02 nm is the bound of the pol-chain smoke study's `make_packages.py` (UnitcellMD
  `studies/2026-12-12_pol-chain-smoke`), whose M1 → R0 copy had 0.014 nm.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .build import created_by
from .package import _save, validate

MATCH_MODES = ("names", "graph")
#: Default largest |r - r0| of a bond after the copy (nm); see the module docstring.
MAX_BOND_DEVIATION_NM = 0.02


class PositionsError(ValueError):
    """The positions cannot be copied as asked."""


@dataclass(frozen=True)
class PositionsReport:
    remapped: dict[
        str, list[int]
    ]  # molecule type -> perm (target atom i takes source atom perm[i])
    largest_bond_deviation_nm: float  # largest |r - r0| over all bonds of the output
    cell_nm: list[list[float]] | None  # the cell of the output (the source's)


def _graph(mt: dict) -> tuple[list[str], set[tuple[int, int]]]:
    elements = [a.get("element", "") for a in mt["atoms"]]
    bonds = {(min(b["atoms"]), max(b["atoms"])) for b in mt.get("bonds", [])}
    return elements, bonds


def match_atoms(target: dict, source: dict) -> list[int]:
    """perm with perm[i] = the source atom that plays target atom i: same element, same bonds.

    The identity is returned whenever it qualifies; otherwise a depth-first search over atoms of
    the same element and degree. For symmetric molecules any automorphism is as good as another
    (the atoms it swaps are bonded alike), and the first one found is taken.
    """
    te, tb = _graph(target)
    se, sb = _graph(source)
    n = len(te)
    if sorted(te) != sorted(se) or len(tb) != len(sb):
        raise PositionsError("the molecule types differ in their atoms or in their bond count")
    if te == se and tb == sb:
        return list(range(n))

    def neighbours(bonds: set[tuple[int, int]]) -> list[set[int]]:
        out: list[set[int]] = [set() for _ in range(n)]
        for i, j in bonds:
            out[i].add(j)
            out[j].add(i)
        return out

    tn, sn = neighbours(tb), neighbours(sb)
    candidates = [
        [j for j in range(n) if se[j] == te[i] and len(sn[j]) == len(tn[i])] for i in range(n)
    ]
    perm: list[int] = []
    used: set[int] = set()

    def fits(i: int, j: int) -> bool:
        if j in used:
            return False
        # bonds to the atoms placed so far must agree both ways
        return all((k in tn[i]) == (pk in sn[j]) for k, pk in enumerate(perm))

    def place(i: int) -> bool:
        if i == n:
            return True
        for j in sorted(candidates[i], key=lambda j: j != i):  # the identity first
            if fits(i, j):
                perm.append(j)
                used.add(j)
                if place(i + 1):
                    return True
                used.discard(perm.pop())
        return False

    if not place(0):
        raise PositionsError("no permutation of the atoms keeps both elements and bonds")
    return perm


def _atoms_of(mt: dict) -> list[tuple[str, str, float]]:
    return [(a["name"], a.get("element", ""), float(a["mass_amu"])) for a in mt["atoms"]]


def _min_image(d: np.ndarray, cell: np.ndarray | None) -> np.ndarray:
    if cell is None:
        return d
    frac = d @ np.linalg.inv(cell)
    return (frac - np.round(frac)) @ cell


def positions_from(
    package: Path | str,
    source: Path | str,
    out: Path | str,
    *,
    note: str,
    match: str = "names",
    max_bond_deviation_nm: float = MAX_BOND_DEVIATION_NM,
    overwrite: bool = False,
) -> PositionsReport:
    """Write `out`: `package` with the positions and cell of `source` (module docstring)."""
    package, source, out = Path(package), Path(source), Path(out)
    if match not in MATCH_MODES:
        raise PositionsError(f"match must be one of {MATCH_MODES}, not {match!r}")
    if not note.strip():
        raise PositionsError("give a note: why these positions (it goes into provenance.notes)")
    if out.exists() and not overwrite:
        raise PositionsError(f"{out} exists; use --force to replace it")
    if out.exists() and not (out / "system.json").is_file():
        raise PositionsError(f"{out} exists and is not a system package; not replacing it")
    if out.resolve() in (package.resolve(), source.resolve()):
        raise PositionsError(f"{out} is one of the inputs; write to another directory")
    raw = (source / "system.json").read_bytes()
    src = json.loads(raw)
    dst = json.loads((package / "system.json").read_text(encoding="utf-8"))
    pairs = [(c["molecule_type"], c["count"]) for c in src["components"]]
    if pairs != [(c["molecule_type"], c["count"]) for c in dst["components"]]:
        raise PositionsError(
            f"the components differ: {pairs} in {source}, "
            f"{[(c['molecule_type'], c['count']) for c in dst['components']]} in {package}"
        )
    perms: dict[str, list[int]] = {}
    for name, _ in pairs:
        if name in perms:
            continue
        t, s = dst["molecule_types"][name], src["molecule_types"][name]
        if match == "names":
            a, b = _atoms_of(t), _atoms_of(s)
            if len(a) != len(b):
                raise PositionsError(f"{name}: {len(b)} atoms in {source}, {len(a)} in {package}")
            for k, (x, y) in enumerate(zip(a, b, strict=True)):
                if x != y:
                    raise PositionsError(
                        f"{name} atom {k} differs: {y} in {source}, {x} in {package} "
                        "(name, element, mass); if only the atom order differs, use match graph"
                    )
            perms[name] = list(range(len(a)))
        else:
            try:
                perms[name] = match_atoms(t, s)
            except PositionsError as e:
                raise PositionsError(f"{name}: {e}") from None
    x_src = np.load(source / "positions.npy").astype(np.float64)
    n_atoms = sum(count * len(dst["molecule_types"][name]["atoms"]) for name, count in pairs)
    if x_src.shape != (n_atoms, 3):
        raise PositionsError(f"{source}/positions.npy has shape {x_src.shape}, not ({n_atoms}, 3)")
    if not np.all(np.isfinite(x_src)):
        raise PositionsError(f"{source}/positions.npy has non-finite values")
    cell = np.asarray(src["cell_nm"], dtype=np.float64) if src.get("cell_nm") else None
    x = np.empty_like(x_src)
    worst, offset = 0.0, 0
    for name, count in pairs:
        mt = dst["molecule_types"][name]
        perm = np.asarray(perms[name], dtype=int)
        n = len(perm)
        for _ in range(count):
            x[offset : offset + n] = x_src[offset + perm]
            for bond in mt.get("bonds", []):
                r0 = bond.get("params", {}).get("r0_nm")
                if r0 is None:
                    continue
                i, j = bond["atoms"]
                d = _min_image(x[offset + i] - x[offset + j], cell)
                worst = max(worst, abs(float(np.linalg.norm(d)) - float(r0)))
            offset += n
    if worst > max_bond_deviation_nm:
        raise PositionsError(
            f"a bond lies {worst:.4f} nm from its r0 (allowed {max_bond_deviation_nm} nm): the "
            "source's geometry does not fit this topology"
        )
    new = copy.deepcopy(dst)
    if cell is None:
        new.pop("cell_nm", None)
    else:
        new["cell_nm"] = cell.tolist()
    remapped = {k: v for k, v in perms.items() if v != list(range(len(v)))}
    sha = hashlib.sha256(raw).hexdigest()
    prov = new.setdefault("provenance", {})
    prov["positions_from"] = {
        "created_by": created_by(),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package": source.name,
        "system_json_sha256": sha,
        "match": match,
        "remapped": remapped,
        "largest_bond_deviation_nm": worst,
        "note": note,
    }
    text = (
        f"positions and cell from {source.name} (system.json sha256 {sha[:12]}) by ucmd-build "
        f"positions, atoms matched by {'name' if match == 'names' else 'element and bond graph'}"
        + (f" (reordered: {', '.join(remapped)})" if remapped else "")
        + f", largest bond deviation from r0 {worst:.4f} nm: {note}"
    )
    prov["notes"] = f"{prov['notes']}; {text}" if prov.get("notes") else text
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    tmp.chmod(0o777 & ~umask)
    try:
        (tmp / "system.json").write_text(
            json.dumps(new, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        _save(tmp / "positions.npy", x)
        validate(tmp)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return PositionsReport(remapped, worst, None if cell is None else cell.tolist())
