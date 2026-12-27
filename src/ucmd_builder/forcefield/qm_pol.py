"""The parameter source `qm-pol`: the polarizable model of stage R1 (iteration 2), from our own QM.

Design: UnitcellMD docs/design/POL-R1-qm-inputs.md (merged as UnitcellMD #57). The form is
OPLS&Pol's (C. Wang, Q. Wu, npj Comput. Mater. 12, 248 (2026)), as in the source `opls-pol` (R0);
only the origin of the numbers changes.

What the source does with a molecule:

1. It finds the molecule's template in the base set (`opls-aa-carbonates`) by graph isomorphism
   and looks the template up in the parameter file. A species without data is refused; there is
   no fallback to R0 or to the fixed-charge set. `source.toml` pins every template by its SHA-256:
   if the base set changes one, the source refuses it until `source.toml` is edited.
2. Bonded terms, masses, the reference geometry and the LJ types and values are the template's
   (OPLS-AA of the base set). Li⁺ takes Dang's LJ as R0 does (opls-pol `lj.json`).
3. Per atom, from the parameter file (matched by template atom name): the permanent charge q'
   (RESP) and, for every heavy atom, a Drude particle with the lumped α (H lumped into its heavy
   atom), k = 2 K_D, q_DP = −√(α k / k_e), m_D, Thole a, all form constants taken from `opls-pol`.
4. Package-wide (`Parameterized.polarization`): Thole screening and cutoff and the Tang–Toennies
   damping of Li⁺ (R0's), the K_LJ table of the file, and the Li⁺ pair overrides of the file
   (`li_pair_overrides`), which the build writes as spec `pair_overrides`.

The parameter file is checked when read: format and version, one entry per atom with the
template's names and elements, Σ q' = the formal charge, Σ α = the molecular A (per atom and
lumped), every K_LJ finite and positive, no pair twice.

Options:
- `params`: a parameter file (path relative to the recipe) instead of the shipped `params.json`;
- `fixed_charge = true`: q' only, no Drude particles and no polarization (the analogue of the
  paper's OPLS-RESP, for the r_CoM runs of design §4 (b)); K_LJ and the overrides are then not
  applied either.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

from ..molecule import MoleculeGraph
from .api import (
    AtomParams,
    Citation,
    DrudeSite,
    PairLJ,
    Parameterized,
    Polarization,
    SourceError,
    SpeciesScale,
    check_options,
)
from .drude import drude_charge_magnitude_e, species_scale_table
from .library import Template, load_set, load_template
from .matching import find_mapping
from .opls_pol import load_model as load_r0
from .units import Units

NAME = "qm-pol"
CHARGE_TOL_E = 1e-4  # the file stores q' to 1e-6 e per atom
ALPHA_TOL_A3 = 1e-4
LI_SPECIES = "Li"


def data_dir() -> Path:
    return Path(str(resources.files("ucmd_builder") / "forcefields" / "qm-pol"))


@dataclass(frozen=True)
class SourceInfo:
    version: int
    description: str
    base_set: str
    params_file: str
    params_format: str
    params_version: int
    species_template: Mapping[str, str]
    template_sha256: Mapping[str, str]  # species -> SHA-256 of its template file
    citations: tuple[Citation, ...]


def load_info() -> SourceInfo:
    doc = tomllib.loads((data_dir() / "source.toml").read_text(encoding="utf-8"))
    return SourceInfo(
        version=int(doc["version"]),
        description=doc["description"],
        base_set=doc["base_set"],
        params_file=doc["params_file"],
        params_format=doc["params_format"],
        params_version=int(doc["params_version"]),
        species_template={sp: v["template"] for sp, v in doc["species"].items()},
        template_sha256={sp: v["template_sha256"] for sp, v in doc["species"].items()},
        citations=tuple(
            Citation(c["what"], c["citation"], c.get("doi"), c.get("url")) for c in doc["citations"]
        ),
    )


@dataclass(frozen=True)
class Params:
    path: Path
    doc: Mapping[str, Any]
    species: Mapping[str, Mapping[str, Any]]
    k_lj: tuple[SpeciesScale, ...]
    pair_lj: tuple[PairLJ, ...]


def _fail(path: Path, msg: str) -> SourceError:
    return SourceError(f"qm-pol: {path.name}: {msg}")


def load_params(path: Path, info: SourceInfo) -> Params:
    """Read and check a parameter file (format of UnitcellMD tools/qm/pol_r1_params.py)."""
    if not path.is_file():
        raise SourceError(
            f"qm-pol: no parameter file {path}. The R1 QM results are not shipped yet; name a "
            "file written by UnitcellMD tools/qm/pol_r1_params.py with the option `params`"
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != info.params_format or doc.get("version") != info.params_version:
        raise _fail(
            path,
            f"format {doc.get('format')!r} version {doc.get('version')!r}, expected "
            f"{info.params_format!r} version {info.params_version}",
        )
    species = doc["species"]
    for sp, entry in species.items():
        atoms = entry["atoms"]
        q = sum(a["q_e"] for a in atoms)
        if abs(q - entry["charge"]) > CHARGE_TOL_E:
            raise _fail(path, f"{sp}: Σ q' = {q:.6f} e, formal charge {entry['charge']}")
        for key in ("alpha_A3", "alpha_lumped_A3"):
            total = sum(a[key] for a in atoms)
            if abs(total - entry["A_A3"]) > ALPHA_TOL_A3:
                raise _fail(path, f"{sp}: Σ {key} = {total:.6f} Å³, A = {entry['A_A3']:.6f} Å³")
        for a in atoms:
            if a["element"] == "H" and a["alpha_lumped_A3"] != 0.0:
                raise _fail(path, f"{sp}.{a['name']}: hydrogen with a lumped α")
            if a["alpha_A3"] < 0.0 or not math.isfinite(a["alpha_A3"]):
                raise _fail(path, f"{sp}.{a['name']}: α = {a['alpha_A3']}")
    scales = []
    for item in doc["k_lj"]:
        pair = tuple(sorted(item["species"]))
        k = item["K"]
        if not set(pair) <= set(species):
            raise _fail(path, f"K_LJ for {pair}: species without data")
        if isinstance(k, bool) or not (isinstance(k, int | float) and math.isfinite(k) and k > 0):
            raise _fail(path, f"K_LJ of {pair} = {k!r}")
        scales.append(SpeciesScale(pair, float(k), f"{item['class']}: {item['origin']}"))  # type: ignore[arg-type]
    pair_lj = []
    for o in doc.get("li_pair_overrides", []):
        a, b = o["species"]
        for sp, name in zip(o["species"], o["atoms"], strict=True):
            if sp not in species or name not in {x["name"] for x in species[sp]["atoms"]}:
                raise _fail(path, f"override {o['species']} {o['atoms']}: unknown atom")
        units = Units.parse(o["units"], f"{path.name} li_pair_overrides")
        pair_lj.append(
            PairLJ(
                (a, b),
                (o["atoms"][0], o["atoms"][1]),  # resolved to source types per molecule
                units.length_nm(o["sigma"]),
                units.energy_kjmol(o["epsilon"]),
                o["origin"],
            )
        )
    return Params(path, doc, species, species_scale_table(scales, ()), tuple(pair_lj))


class QmPolSource:
    """Stage R1: OPLS&Pol's form with q', α and K_LJ from our QM (UnitcellMD tools/qm)."""

    name: ClassVar[str] = NAME
    version: ClassVar[str] = "1"
    OPTIONS: ClassVar[set[str]] = {"params", "fixed_charge"}

    def parameterize(
        self, molecule: MoleculeGraph, options: Mapping[str, Any], *, base_dir: Path
    ) -> Parameterized:
        check_options(self.name, options, self.OPTIONS)
        info = load_info()
        fixed = options.get("fixed_charge", False)
        if not isinstance(fixed, bool):
            raise SourceError("qm-pol option fixed_charge must be true or false")
        path = (
            (base_dir / str(options["params"])).resolve()
            if "params" in options
            else data_dir() / info.params_file
        )
        params = load_params(path, info)
        species, template, mapping = self._match(info, params, molecule)
        order = [0] * len(mapping)
        for t, k in enumerate(mapping):
            order[k] = t
        base = template.parameters.reordered(order)
        entry = params.species[species]
        by_name = {a["name"]: a for a in entry["atoms"]}
        if sorted(by_name) != sorted(a.name for a in base.atoms) or len(by_name) != len(base.atoms):
            raise SourceError(
                f"qm-pol: {species} in {path.name} has atoms {sorted(by_name)}, the template "
                f"{template.name} has {sorted(a.name for a in base.atoms)}"
            )
        for k, a in enumerate(base.atoms):
            if by_name[a.name]["element"] != molecule.elements[k]:
                raise SourceError(f"qm-pol: {species}.{a.name}: element differs from the template")
        r0 = load_r0()
        atoms = tuple(
            AtomParams(a.name, a.type, float(by_name[a.name]["q_e"]), a.mass_amu)
            for a in base.atoms
        )
        lj = dict(base.lj)
        if species == LI_SPECIES:
            (li_type,) = {a.type for a in atoms}
            lj = {li_type: r0.lj["Li+"]["Li"]}  # Dang, as adopted by OPLS&Pol (R0)
        record: dict[str, Any] = {
            "source": NAME,
            "species": species,
            "params_file": path.name,
            "params_stage": params.doc.get("stage"),
            "params_generated": params.doc.get("generated"),
            "params_smoke": params.doc.get("smoke", False),
            "params_choices": params.doc.get("choices"),
            "bonded_and_lj_from": base.source_id,
            "fixed_charge": fixed,
        }
        common = {
            "atoms": atoms,
            "lj": lj,
            "bonds": base.bonds,
            "angles": base.angles,
            "dihedrals": base.dihedrals,
            "impropers": base.impropers,
            "constraints": base.constraints,
            "conventions": base.conventions,
            "citations": info.citations + base.citations,
            "source_id": f"{NAME}/{species}@{info.version}",
            "coordinates_nm": base.coordinates_nm,
            "description": f"{template.description} (stage R1, our QM)",
            "record": record,
        }
        if fixed:
            return Parameterized(**common)
        drude: list[DrudeSite | None] = []
        for a in base.atoms:
            alpha = float(by_name[a.name]["alpha_lumped_A3"])
            if molecule.elements[len(drude)] == "H" or alpha == 0.0:
                drude.append(None)
                continue
            q_d = drude_charge_magnitude_e(r0.alpha_units.volume_nm3(alpha), r0.k_drude)
            drude.append(DrudeSite(-q_d, r0.k_drude, r0.drude_mass_amu, r0.thole_a))
        type_of = {a.name: a.type for a in atoms}
        pair_lj = tuple(self._resolve_pair(p, species, type_of, info) for p in params.pair_lj)
        polarization = Polarization(
            model=f"{NAME}@{info.version}:{path.name}",
            species=species,
            thole_screening=r0.thole_screening,
            thole_cutoff_nm=r0.thole_cutoff_nm,
            damping=r0.damping,
            damped_types=tuple(dict.fromkeys(a.type for a in atoms))
            if species == LI_SPECIES
            else (),
            species_scale=params.k_lj,
            pair_lj=pair_lj,
        )
        return Parameterized(**common, drude=tuple(drude), polarization=polarization)

    @staticmethod
    def _resolve_pair(p: PairLJ, species: str, type_of: Mapping[str, str], info) -> PairLJ:
        """Atom names of the file → source types. The type of the other species' atom comes
        from its template (the types are the base set's, not the file's)."""
        types = []
        for sp, name in zip(p.species, p.types, strict=True):
            if sp == species:
                types.append(type_of[name])
            else:
                t = load_template(info.base_set, info.species_template[sp])
                t.check_pin(NAME, info.template_sha256[sp])
                types.append(next(a.type for a in t.parameters.atoms if a.name == name))
        return PairLJ(p.species, (types[0], types[1]), p.sigma_nm, p.epsilon_kjmol, p.origin)

    @staticmethod
    def _match(
        info: SourceInfo, params: Params, molecule: MoleculeGraph
    ) -> tuple[str, Template, tuple[int, ...]]:
        data_set = load_set(info.base_set)
        species_of = {t: sp for sp, t in info.species_template.items()}
        for name in data_set.template_names():
            template = load_template(data_set.name, name)
            mapping = find_mapping(
                template.graph.elements, template.graph.bonds, molecule.elements, molecule.bonds
            )
            if mapping is None:
                continue
            sp = species_of.get(name)
            if sp is None or sp not in params.species:
                raise SourceError(
                    f"qm-pol: {molecule.name} matches the {name} template, but "
                    f"{params.path.name} has no data for it (species with data: "
                    f"{', '.join(sorted(params.species))})"
                )
            if template.graph.formal_charge != molecule.formal_charge:
                raise SourceError(
                    f"qm-pol: {molecule.name} has formal charge {molecule.formal_charge}, "
                    f"{name} has {template.graph.formal_charge}"
                )
            template.check_pin(NAME, info.template_sha256[sp])
            return sp, template, mapping
        raise SourceError(
            f"qm-pol: {molecule.name} ({molecule.formula()}) matches no template of {info.base_set}"
        )
