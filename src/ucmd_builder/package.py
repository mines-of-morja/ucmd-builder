"""Writing a built system as a spec v0.1 system package (spec/system-package.md).

The package is written to a temporary directory next to the target and checked with the
reference validator (`ucmd-spec`). Only a valid package is moved into place, so a failed
build never leaves a half-written or invalid package behind.

Atom types are prefixed with their molecule type (`EC.opls_800`). Generators such as
LigParGen number their types per molecule, so the bare names would collide (ADR 0009).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ucmd_spec.system import validate_system_package

from .build import BuildError, BuiltMolecule, BuiltSystem, type_name

#: The spec version a package declares: the lowest that expresses it, so packages without
#: the 0.1.2 key stay byte-identical to earlier builds.
SPEC_BASE = "0.1.0"
SPEC_PAIR_OVERRIDES = "0.1.2"  # forcefield.pair_overrides (ADR 0015)
SPEC_DRUDE = "0.2.0"  # Drude sites, forcefield.drude, lj_species_scale (ADR 0026, proposed)

UNITS = {
    "length": "nm",
    "time": "ps",
    "mass": "amu",
    "energy": "kJ/mol",
    "charge": "e",
    "temperature": "K",
    "angle": "deg",
}
PACKAGE_FILES = ("system.json", "positions.npy", "velocities.npy")


def _number(value: float | int) -> float | int:
    return int(value) if isinstance(value, int | np.integer) else float(value)


def _interactions(items: tuple, kind: str) -> list[dict[str, Any]]:
    return [
        {
            "atoms": [int(a) for a in item.atoms],
            "form": item.form,
            "params": {k: _number(v) for k, v in item.params.items()},
        }
        for item in items
    ]


def molecule_type_json(m: BuiltMolecule) -> dict[str, Any]:
    p = m.params
    graph_bonds = set(m.graph.bonds)
    param_bonds = {tuple(sorted(b.atoms)) for b in p.bonds}
    if graph_bonds - param_bonds:
        raise BuildError(
            f"{m.name}: bonds {sorted(graph_bonds - param_bonds)} have no parameters; a "
            "parameterized spec v0.1 package needs parameters for every bond"
        )
    doc: dict[str, Any] = {}
    if m.description:
        doc["description"] = m.description
    doc["formal_charge_e"] = int(m.graph.formal_charge)
    doc["atoms"] = [
        {
            "name": a.name,
            "element": m.graph.elements[k],
            "mass_amu": float(a.mass_amu),
            "charge_e": float(a.charge_e),
            "type": type_name(m.name, a.type),
        }
        for k, a in enumerate(p.atoms)
    ]
    if p.drude is not None:
        for atom, site in zip(doc["atoms"], p.drude, strict=True):
            if site is not None:
                atom["drude"] = {
                    "charge_e": float(site.charge_e),
                    "k_kjmol_nm2": float(site.k_kjmol_nm2),
                    "mass_amu": float(site.mass_amu),
                    "thole_a": float(site.thole_a),
                }
    doc["bonds"] = _interactions(p.bonds, "bond")
    for key, items in (
        ("angles", p.angles),
        ("dihedrals", p.dihedrals),
        ("impropers", p.impropers),
    ):
        if items:
            doc[key] = _interactions(items, key)
    if p.constraints:
        doc["constraints"] = [
            {"atoms": [int(c.atoms[0]), int(c.atoms[1])], "length_nm": float(c.length_nm)}
            for c in p.constraints
        ]
    return doc


def forcefield_json(built: BuiltSystem) -> dict[str, Any]:
    c = built.conventions
    families = sorted(
        {m.params.conventions.family for m in built.molecules if m.params.conventions.family}
    )
    sources = sorted({m.params.source_id.split("/")[0].split("#")[0] for m in built.molecules})
    atom_types: dict[str, dict[str, float]] = {}
    for m in built.molecules:
        for source_type in dict.fromkeys(a.type for a in m.params.atoms):
            lj = m.params.lj[source_type]
            atom_types[type_name(m.name, source_type)] = {
                "sigma_nm": float(lj.sigma_nm),
                "epsilon_kjmol": float(lj.epsilon_kjmol),
            }
    out: dict[str, Any] = {
        "name": f"{' + '.join(families) or 'force field'} ({', '.join(sources)})",
        "combination_rule": c.combination_rule,
        "scale_14_lj": float(c.scale_14_lj),
        "scale_14_coulomb": float(c.scale_14_coulomb),
        "atom_types": atom_types,
    }
    if built.pair_overrides:
        for o in built.pair_overrides:
            unknown = [t for t in o.types if t not in atom_types]
            if unknown:
                raise BuildError(
                    f"pair_override {list(o.types)}: unknown atom type {unknown[0]!r}; the "
                    f"package has {sorted(atom_types)}"
                )
        out["pair_overrides"] = [
            {
                "types": list(o.types),
                "sigma_nm": float(o.sigma_nm),
                "epsilon_kjmol": float(o.epsilon_kjmol),
                "description": o.description or o.citation,
            }
            for o in built.pair_overrides
        ]
    if built.polarization is not None:
        out["drude"] = built.polarization.drude
        out["lj_species_scale"] = built.polarization.lj_species_scale
    return out


def system_document(built: BuiltSystem, created_utc: str) -> dict[str, Any]:
    names = [m.name for m in built.molecules]
    if len(set(names)) != len(names):
        raise BuildError(f"molecule type names must be unique: {names}")
    L = float(built.box_nm)
    doc: dict[str, Any] = {
        "format": "ucmd-system",
        "spec_version": SPEC_DRUDE
        if built.polarization is not None
        else SPEC_PAIR_OVERRIDES
        if built.pair_overrides
        else SPEC_BASE,
        "name": built.name,
    }
    if built.description:
        doc["description"] = built.description
    provenance = {"created_by": built.provenance["created_by"], "created_utc": created_utc}
    provenance.update({k: v for k, v in built.provenance.items() if k != "created_by"})
    doc.update(
        {
            "units": UNITS,
            "periodicity": [True, True, True],
            "cell_nm": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
            "molecule_types": {m.name: molecule_type_json(m) for m in built.molecules},
            "components": [
                {"molecule_type": m.name, "count": int(n)}
                for m, n in zip(built.molecules, built.counts, strict=True)
            ],
            "atom_count": built.atom_count,
            "forcefield": forcefield_json(built),
            "provenance": provenance,
        }
    )
    return doc


def _save(path: Path, array: np.ndarray) -> None:
    data = np.ascontiguousarray(array, dtype="<f8")
    with path.open("wb") as f:
        np.lib.format.write_array(f, data, version=(1, 0), allow_pickle=False)


def validate(directory: Path) -> None:
    """Run the reference validator; any error is a builder bug and stops the build."""
    try:
        report = validate_system_package(directory)
    except FileNotFoundError as e:
        raise BuildError(
            f"the spec validator cannot find the spec's JSON Schemas ({e.filename}); reinstall "
            "ucmd-spec (its wheel ships them) or, if UCMD_SPEC_DIR is set, point it at the "
            "spec/ directory of a UnitcellMD checkout"
        ) from None
    if not report.ok:
        issue = report.error
        assert issue is not None
        raise BuildError(
            f"the builder produced an invalid package ({issue.code}: {issue.message} at "
            f"{issue.location}); this is a builder bug, please report it"
        )


def write_package(
    built: BuiltSystem,
    directory: Path | str,
    *,
    overwrite: bool = False,
    created_utc: str | None = None,
) -> Path:
    """Write and validate the package; return its path."""
    target = Path(directory)
    if target.exists():
        if not overwrite:
            raise BuildError(f"{target} exists; use --force to replace it")
        if not target.is_dir() or not (target / "system.json").is_file():
            raise BuildError(f"{target} exists and is not a system package; not replacing it")
        extra = sorted(
            p.name for p in target.iterdir() if p.name not in (*PACKAGE_FILES, "README.md")
        )
        if extra:
            raise BuildError(
                f"{target} contains other files ({', '.join(extra)}); not replacing it"
            )
    stamp = created_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = system_document(built, stamp)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    umask = os.umask(0)
    os.umask(umask)
    tmp.chmod(0o777 & ~umask)  # mkdtemp creates 0700; a package is an ordinary directory
    try:
        (tmp / "system.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        _save(tmp / "positions.npy", built.positions_nm)
        if built.velocities_nm_ps is not None:
            _save(tmp / "velocities.npy", built.velocities_nm_ps)
        validate(tmp)
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target
