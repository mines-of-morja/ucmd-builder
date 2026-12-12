"""Drude oscillators: the charge–polarizability relation and the package-wide settings.

**The relation, in spec units.** A Drude particle of charge q_D on a spring E = ½ k d² in a
uniform field E_field (kJ mol⁻¹ nm⁻¹ e⁻¹) moves to d = q_D E_field / k, so the induced dipole is
μ = q_D d = (q_D² / k) E_field. Written as a polarizability volume α = α_SI / (4πε₀) (nm³, the
quantity tables print in Å³), the dipole in a field is μ = α E_field / k_e with
k_e = e²N_A/(4πε₀) = 138.935… kJ mol⁻¹ nm e⁻² (spec/units.md). Hence

    α = k_e q_D² / k        and        |q_D| = √(α k / k_e).

OPLS&Pol prints the same relation as q_D = √(α · 2K_D) (SI Eq. 13) in LAMMPS `real` units, where
the spring is U = K_D d² (so k = 2K_D) and k_e is hidden in the unit system.

The provisional package format (spec v0.2.0 proposal) is written by `package.py`; this module
only computes and checks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..constants import COULOMB_KJMOL_NM_PER_E2
from .api import Damping, Parameterized, Polarization, SourceError, SpeciesScale


def drude_charge_magnitude_e(alpha_nm3: float, k_kjmol_nm2: float) -> float:
    """|q_D| (e) of a Drude oscillator with polarizability volume α (nm³) and spring k
    (kJ mol⁻¹ nm⁻², E = ½ k d²): √(α k / k_e)."""
    if not (alpha_nm3 > 0.0 and k_kjmol_nm2 > 0.0):
        raise SourceError(f"Drude oscillator needs α > 0 and k > 0, got {alpha_nm3}, {k_kjmol_nm2}")
    return math.sqrt(alpha_nm3 * k_kjmol_nm2 / COULOMB_KJMOL_NM_PER_E2)


def polarizability_nm3(charge_e: float, k_kjmol_nm2: float) -> float:
    """α (nm³) of a Drude oscillator with charge q_D (e, either sign) and spring k: k_e q_D² / k."""
    return COULOMB_KJMOL_NM_PER_E2 * charge_e**2 / k_kjmol_nm2


def lumped_polarizabilities(
    elements: Sequence[str], bonds: Sequence[tuple[int, int]], alpha: Sequence[float]
) -> list[float | None]:
    """α of every heavy atom plus the α of its bonded hydrogens; None for hydrogens.

    A hydrogen must have exactly one bond (to a heavy atom); anything else is refused.
    """
    out: list[float | None] = [
        None if e == "H" else float(a) for e, a in zip(elements, alpha, strict=True)
    ]
    partners: list[list[int]] = [[] for _ in elements]
    for i, j in bonds:
        partners[i].append(j)
        partners[j].append(i)
    for h, element in enumerate(elements):
        if element != "H":
            continue
        if len(partners[h]) != 1 or elements[partners[h][0]] == "H":
            raise SourceError(f"hydrogen {h} must have one bond to a heavy atom to lump its α")
        heavy = partners[h][0]
        value = out[heavy]
        assert value is not None
        out[heavy] = value + float(alpha[h])
    return out


# ---------------------------------------------------------------------------------------------
# The package-wide part: Thole and damping settings, and the K_LJ table over molecule types.


@dataclass(frozen=True)
class PackagePolarization:
    """`forcefield.drude` and `forcefield.lj_species_scale` of one package, JSON-ready except
    for the type prefix, plus the provenance of every K_LJ."""

    drude: dict[str, Any]
    lj_species_scale: list[dict[str, Any]]
    record: dict[str, Any]
    pair_overrides: list[dict[str, Any]] = field(default_factory=list)
    """Pair overrides the model carries (PairLJ), as package types: `types`, `sigma_nm`,
    `epsilon_kjmol`, `citation`."""


def resolve_package(
    molecules: Sequence[tuple[str, Parameterized]], type_name: Callable[[str, str], str]
) -> PackagePolarization | None:
    """Collect the package-wide Drude settings of the named, parameterized molecules.

    `type_name(molecule, source_type)` gives the package type name. Returns None if no molecule
    has Drude particles. Refused, with the reason: polarizable and fixed-charge molecules in one
    package; molecules whose models differ; a species pair without K_LJ.
    """
    polar = [(name, p) for name, p in molecules if p.is_polarizable]
    if not polar:
        return None
    fixed = [name for name, p in molecules if not p.is_polarizable]
    if fixed:
        raise SourceError(
            f"{', '.join(fixed)} have no Drude particles, {', '.join(n for n, _ in polar)} do: "
            "mixing polarizable and fixed-charge molecules in one package is not defined "
            "(no K_LJ or Thole rule covers the pair)"
        )
    models: list[Polarization] = []
    for name, p in polar:
        if p.polarization is None:
            raise SourceError(f"{name}: Drude particles without the model's package settings")
        models.append(p.polarization)
    first = models[0]
    for (name, _), m in zip(polar, models, strict=True):
        if m.shared() != first.shared():
            raise SourceError(
                f"{name} and {polar[0][0]} come from different polarizable models or options "
                f"({m.model} and {first.model}); one package uses one model"
            )
    table = {s.species: s for s in first.species_scale}
    scales: list[dict[str, Any]] = []
    record: list[dict[str, Any]] = []
    for a in range(len(polar)):
        for b in range(a, len(polar)):
            (name_a, _), (name_b, _) = polar[a], polar[b]
            key = tuple(sorted((models[a].species, models[b].species)))
            entry = table.get(key)  # type: ignore[arg-type]
            if entry is None:
                raise SourceError(
                    f"{first.model}: no K_LJ for the species pair {key[0]}–{key[1]} (molecules "
                    f"{name_a}, {name_b}); the source does not print it. Supply it explicitly with "
                    "the source option `unlisted_k_lj` and a reason"
                )
            scales.append(
                {"molecule_types": [name_a, name_b], "epsilon_scale": entry.epsilon_scale}
            )
            record.append(
                {
                    "molecule_types": [name_a, name_b],
                    "species": list(key),
                    "epsilon_scale": entry.epsilon_scale,
                    "origin": entry.origin,
                }
            )
    drude: dict[str, Any] = {
        "thole_screening": first.thole_screening,
        "thole_cutoff_nm": first.thole_cutoff_nm,
    }
    damping = _damping(polar, models, first.damping, type_name)
    if damping:
        drude["damping"] = damping
    overrides = _pair_overrides(polar, models, type_name)
    rec: dict[str, Any] = {"model": first.model, "lj_species_scale": record}
    if overrides:
        rec["pair_overrides"] = overrides
    return PackagePolarization(drude, scales, rec, overrides)


def _pair_overrides(
    polar: Sequence[tuple[str, Parameterized]],
    models: Sequence[Polarization],
    type_name: Callable[[str, str], str],
) -> list[dict[str, Any]]:
    """The model's PairLJ entries whose two species are both in the package, as package types.
    A species that appears as several molecule types gets the override for each of them."""
    by_species: dict[str, list[str]] = {}
    for (name, _), m in zip(polar, models, strict=True):
        by_species.setdefault(m.species, []).append(name)
    out = []
    for p in models[0].pair_lj:
        for mol_a in by_species.get(p.species[0], []):
            for mol_b in by_species.get(p.species[1], []):
                out.append(
                    {
                        "types": [type_name(mol_a, p.types[0]), type_name(mol_b, p.types[1])],
                        "sigma_nm": p.sigma_nm,
                        "epsilon_kjmol": p.epsilon_kjmol,
                        "citation": p.origin,
                    }
                )
    return out


def _damping(
    polar: Sequence[tuple[str, Parameterized]],
    models: Sequence[Polarization],
    damping: Damping | None,
    type_name: Callable[[str, str], str],
) -> list[dict[str, Any]]:
    cores = [
        type_name(name, t)
        for (name, _), m in zip(polar, models, strict=True)
        for t in m.damped_types
    ]
    if damping is None or not cores:
        return []
    return [
        {
            "form": damping.form,
            "core_types": cores,
            "b_per_nm": damping.b_per_nm,
            "c": damping.c,
            "order": damping.order,
        }
    ]


def species_scale_table(
    printed: Sequence[SpeciesScale], supplied: Sequence[SpeciesScale]
) -> tuple[SpeciesScale, ...]:
    """The printed K_LJ table plus explicitly supplied pairs; a supplied pair may not replace a
    printed one, and no pair may appear twice."""
    out: dict[tuple[str, str], SpeciesScale] = {}
    for s in printed:
        if s.species in out:
            raise SourceError(f"K_LJ of {s.species} is printed twice")
        out[s.species] = s
    for s in supplied:
        if s.species in out:
            what = "printed by the source" if out[s.species] in printed else "supplied twice"
            raise SourceError(f"K_LJ of {s.species[0]}–{s.species[1]} is {what}; not replacing it")
        out[s.species] = s
    return tuple(out[k] for k in sorted(out))
