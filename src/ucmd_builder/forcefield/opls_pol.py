"""The parameter source `opls-pol`: OPLS&Pol as published (stage R0, iteration 2).

C. Wang, Q. Wu, npj Comput. Mater. 12, 248 (2026), doi 10.1038/s41524-026-02118-6. The numbers
are data files in `ucmd_builder/forcefields/opls-pol/` (see its `source.toml` for the provenance);
nothing is read from outside the builder.

What the source does with a molecule:

1. It finds the molecule's template in the base library set (`opls-aa-carbonates`) by graph
   isomorphism. A template of that set that OPLS&Pol does not cover (VC, PC, …) is refused with the
   reason; there is no fallback. `source.toml` pins every template it covers by its SHA-256: if the
   library set changes one, the source refuses it until `source.toml` is edited.
2. Bonded terms, masses and the reference geometry are the template's (OPLS-AA, the paper's family;
   LigParGen for the carbonates, CL&P for PF₆⁻). They are reordered onto the molecule.
3. Every atom gets its label of SI Tables 7–9 from the molecule graph (`label_atoms`), then:
   - its charge q' (SI Tables 7, 8; ions at ±1, no scaling);
   - its LJ type from SI Fig. 2 (`lj.json`; the package type is the label, e.g. `EC.C21`);
   - a Drude particle if it is not a hydrogen (Li⁺ included, as in the paper's LAMMPS input):
     α = α(atom) + Σ α(bonded H) (SI Note 2), k = 2 K_D (SI Eq. 9, U = K_D d²),
     q_DP = −√(α k / k_e) (SI Eqs. 12, 13), m_D = 0.4 amu, Thole a = 2.6.
4. The package-wide settings (Thole screening and cutoff, Tang–Toennies damping of the Li⁺ core,
   the K_LJ table of SI Table 10) travel in `Parameterized.polarization`; the build turns them into
   `forcefield.drude` and `forcefield.lj_species_scale`.

Options:
- `unlisted_k_lj`: K_LJ for species pairs that the paper does not print (PF₆⁻–PF₆⁻, EMC–DMC;
  every Li⁺ pair is 1), as
  `[{species = ["PF6-", "PF6-"], epsilon_scale = 1.0, reason = "…"}]`. Without
  it such a pair stops the build. The reason is recorded in the package's provenance.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

from ..molecule import MoleculeGraph
from .api import (
    LJ,
    AtomParams,
    Citation,
    Damping,
    DrudeSite,
    Parameterized,
    Polarization,
    SourceError,
    SpeciesScale,
    check_options,
)
from .drude import drude_charge_magnitude_e, lumped_polarizabilities, species_scale_table
from .library import Template, load_set, load_template
from .matching import find_mapping
from .units import Units

NAME = "opls-pol"
SOURCE_KEYS = {
    "name",
    "version",
    "description",
    "licence",
    "base_set",
    "transcription",
    "drude",
    "species",
    "not_covered",
    "k_lj",
    "citations",
}


def data_dir() -> Path:
    return Path(str(resources.files("ucmd_builder") / "forcefields" / "opls-pol"))


@dataclass(frozen=True)
class Model:
    """The source's data in spec units (one instance per process)."""

    version: int
    description: str
    licence: str
    base_set: str
    transcription: Mapping[str, str]
    species_template: Mapping[str, str]
    template_sha256: Mapping[str, str]  # species -> SHA-256 of its template file
    not_covered: Mapping[str, str]
    charges: Mapping[str, Mapping[str, float]]  # species -> label -> q' (e)
    alpha_A3: Mapping[str, Mapping[str, float]]  # species -> label -> α as printed (Å³)
    totals_A3: Mapping[str, float]  # species -> printed A (Å³)
    counts: Mapping[str, Mapping[str, int]]  # species -> label -> n
    lj: Mapping[str, Mapping[str, LJ]]  # species -> label -> LJ (spec units)
    k_lj: tuple[SpeciesScale, ...]
    alpha_units: Units
    k_drude: float  # kJ mol⁻¹ nm⁻², ½k form
    drude_mass_amu: float
    thole_a: float
    thole_cutoff_nm: float
    thole_screening: str
    lump_hydrogens: bool
    damping: Damping
    damped_species: tuple[str, ...]
    citations: tuple[Citation, ...]


@cache
def load_model() -> Model:
    root = data_dir()
    doc = tomllib.loads((root / "source.toml").read_text(encoding="utf-8"))
    unknown = set(doc) - SOURCE_KEYS
    if unknown:
        raise SourceError(f"{root / 'source.toml'}: unknown key(s) {sorted(unknown)}")
    params = json.loads((root / "parameters.json").read_text(encoding="utf-8"))
    lj_doc = json.loads((root / "lj.json").read_text(encoding="utf-8"))
    tables = {**params["molecules"], **params["ions"]}
    species = dict(doc["species"])
    missing = sorted(set(species) - set(tables))
    if missing:
        raise SourceError(f"opls-pol: species {missing} are not in parameters.json")
    charges: dict[str, dict[str, float]] = {}
    alpha: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}
    totals: dict[str, float] = {}
    for sp in species:
        atoms = tables[sp]["atoms"]
        charges[sp] = {a["label"]: float(a["q"]) for a in atoms}
        counts[sp] = {a["label"]: int(a["n"]) for a in atoms}
        # Li⁺: Table 8 has no atomic α column; Table 9 prints α(Li) = A = 0.019 Å³.
        alpha[sp] = {
            a["label"]: float(tables[sp]["A"] if a["alpha"] is None else a["alpha"]) for a in atoms
        }
        totals[sp] = float(tables[sp]["A"])
    lj_units = Units.parse(_lj_units(lj_doc["units"]), "opls-pol lj.json")
    lj: dict[str, dict[str, LJ]] = {}
    for sp in species:
        sites = lj_doc["sites"][sp]
        lj[sp] = {}
        for label in charges[sp]:
            t = lj_doc["types"][sites[label]]
            lj[sp][label] = LJ(
                lj_units.length_nm(t["sigma_A"]), lj_units.energy_kjmol(t["epsilon_kcalmol"])
            )
    k_doc = doc["k_lj"]
    printed: list[SpeciesScale] = []
    for pair in params["pairs"]:
        key = tuple(sorted((pair["species_1"], pair["species_2"])))
        if not set(key) <= set(species):
            continue
        if k_doc["unscaled_species"] in key:
            continue  # below: every Li+ pair, whether Table 10 has a row for it or not
        if "K_LJ" not in pair:
            raise SourceError(f"opls-pol: pair {key} has no K_LJ and is not a Li+ pair")
        printed.append(SpeciesScale(key, float(pair["K_LJ"]), "OPLS&Pol SI Table 10"))  # type: ignore[arg-type]
    for sp in species:
        key = tuple(sorted((k_doc["unscaled_species"], sp)))
        origin = "OPLS&Pol main text: LJ parameters involving Li+ are unscaled"
        printed.append(SpeciesScale(key, float(k_doc["unscaled_value"]), origin))  # type: ignore[arg-type]
    d = doc["drude"]
    units = Units.parse(d["units"], "opls-pol source.toml [drude]")
    tt = d["tang_toennies"]
    return Model(
        version=int(doc["version"]),
        description=doc["description"],
        licence=doc["licence"],
        base_set=doc["base_set"],
        transcription=dict(doc["transcription"]),
        species_template={sp: v["template"] for sp, v in species.items()},
        template_sha256={sp: v["template_sha256"] for sp, v in species.items()},
        not_covered=dict(doc.get("not_covered", {})),
        charges=charges,
        alpha_A3=alpha,
        totals_A3=totals,
        counts=counts,
        lj=lj,
        k_lj=species_scale_table(printed, ()),
        alpha_units=units,
        k_drude=units.bond_k(d["k_D"]),
        drude_mass_amu=float(d["mass_amu"]),
        thole_a=float(d["thole_a"]),
        thole_cutoff_nm=float(d["thole_cutoff_nm"]),
        thole_screening=str(d["thole_screening"]),
        lump_hydrogens=bool(d["lump_hydrogens"]),
        damping=Damping(
            "tang-toennies",
            Units.parse({"length": "angstrom"}, "tang_toennies").per_nm(tt["b_per_angstrom"]),
            float(tt["c"]),
            int(tt["order"]),
        ),
        damped_species=tuple(tt["species"]),
        citations=tuple(
            Citation(c["what"], c["citation"], c.get("doi"), c.get("url")) for c in doc["citations"]
        ),
    )


def _lj_units(text: str) -> dict[str, str]:
    """lj.json declares 'sigma in angstrom, epsilon in kcal/mol; …'; accept only that."""
    if not text.startswith("sigma in angstrom, epsilon in kcal/mol"):
        raise SourceError(f"opls-pol lj.json: unexpected units {text!r}")
    return {"energy": "kcal/mol", "length": "angstrom"}


# ---------------------------------------------------------------------------------------------
# Labels of SI Tables 7-9 on a molecule graph


def label_atoms(
    species: str, elements: Sequence[str], bonds: Sequence[tuple[int, int]]
) -> list[str]:
    """The SI Table 7–9 label of every atom, from elements and bonds only (never names or order).

    - EC (C21/O21/C22/O22/H21) and DMC (C51/O51/C52/O52/H51): the carbonate C is C22/C52, its
      double-bonded (one-neighbour) O is O22/O52, the other O are O21/O51, the other C are C21/C51,
      every H is H21/H51.
    - EMC, as drawn in SI Fig. 1 (second reading, 2026-12-06):
      H42₃C44–C42H41₂–O42–C41(=O41)–O43–C43H43₃.
      The ether O next to the CH₂ is O42, the other O43; the CH₂ is C42, the CH₃ bonded to O is C43,
      the CH₃ bonded to C is C44; H on C42, C43, C44 are H41, H43, H42.
    - Li⁺: Li. PF₆⁻: P and FP.
    """
    n = len(elements)
    nb: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        nb[i].append(j)
        nb[j].append(i)

    def count(i: int, element: str) -> int:
        return sum(elements[k] == element for k in nb[i])

    if species == "Li+":
        if list(elements) != ["Li"]:
            raise SourceError(f"Li+: expected one Li atom, got {list(elements)}")
        return ["Li"]
    if species == "PF6-":
        return ["P" if e == "P" else "FP" for e in elements]
    if species not in ("EC", "EMC", "DMC"):
        raise SourceError(f"opls-pol: no labelling rule for {species}")
    carbonate = {"EC": "2", "DMC": "5", "EMC": "4"}[species]
    labels = [""] * n
    for i, e in enumerate(elements):
        if e == "C" and count(i, "O") == 3:
            labels[i] = f"C{carbonate}{'2' if species != 'EMC' else '1'}"
        elif e == "O" and len(nb[i]) == 1:
            labels[i] = f"O{carbonate}{'2' if species != 'EMC' else '1'}"
        elif e == "O":
            if species != "EMC":
                labels[i] = f"O{carbonate}1"
            else:
                alkyl = [k for k in nb[i] if elements[k] == "C" and count(k, "O") == 1]
                if len(alkyl) != 1:
                    raise SourceError("EMC: an ether O without exactly one alkyl C")
                labels[i] = "O42" if count(alkyl[0], "H") == 2 else "O43"
        elif e == "C":
            if species != "EMC":
                labels[i] = f"C{carbonate}1"
            elif count(i, "H") == 2:
                labels[i] = "C42"
            else:
                labels[i] = "C43" if count(i, "O") == 1 else "C44"
        elif e != "H":
            raise SourceError(f"{species}: unexpected element {e}")
    hydrogen = {"C21": "H21", "C51": "H51", "C42": "H41", "C43": "H43", "C44": "H42"}
    for i, e in enumerate(elements):
        if e == "H":
            if len(nb[i]) != 1 or labels[nb[i][0]] not in hydrogen:
                raise SourceError(f"{species}: hydrogen {i} is not on an alkyl carbon")
            labels[i] = hydrogen[labels[nb[i][0]]]
    return labels


# ---------------------------------------------------------------------------------------------
# The source


def _supplied_k_lj(value: Any, species: Sequence[str]) -> tuple[SpeciesScale, ...]:
    where = "opls-pol option unlisted_k_lj"
    if not isinstance(value, list):
        raise SourceError(
            f'{where} must be a list of tables {{species = ["A", "B"], epsilon_scale = …, '
            'reason = "…"}'
        )
    out = []
    for k, item in enumerate(value):
        if not isinstance(item, Mapping) or set(item) != {"species", "epsilon_scale", "reason"}:
            raise SourceError(f"{where}[{k}] needs exactly species, epsilon_scale and reason")
        pair = item["species"]
        if not (isinstance(pair, list) and len(pair) == 2 and all(p in species for p in pair)):
            raise SourceError(
                f"{where}[{k}].species must be two of {sorted(species)}, got {pair!r}"
            )
        scale = item["epsilon_scale"]
        if (
            isinstance(scale, bool)
            or not isinstance(scale, int | float)
            or not (math.isfinite(scale) and scale >= 0)
        ):
            raise SourceError(f"{where}[{k}].epsilon_scale must be a number ≥ 0, got {scale!r}")
        reason = item["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise SourceError(f"{where}[{k}].reason must say why this value is used")
        out.append(
            SpeciesScale(
                tuple(sorted(pair)),  # type: ignore[arg-type]
                float(scale),
                f"not printed in OPLS&Pol; supplied by the recipe: {reason}",
            )
        )
    return tuple(out)


class OplsPolSource:
    """OPLS&Pol (Wang & Wu 2026), stage R0: the published polarizable model as printed."""

    name: ClassVar[str] = NAME
    version: ClassVar[str] = "1"
    OPTIONS: ClassVar[set[str]] = {"unlisted_k_lj"}

    def parameterize(
        self, molecule: MoleculeGraph, options: Mapping[str, Any], *, base_dir: Path
    ) -> Parameterized:
        check_options(self.name, options, self.OPTIONS)
        model = load_model()
        supplied = _supplied_k_lj(options.get("unlisted_k_lj", []), list(model.species_template))
        species, template, mapping = self._match(model, molecule)
        order = [0] * len(mapping)
        for t, k in enumerate(mapping):
            order[k] = t
        base = template.parameters.reordered(order)
        labels = label_atoms(species, molecule.elements, molecule.bonds)
        found = {label: labels.count(label) for label in set(labels)}
        if found != dict(model.counts[species]):
            raise SourceError(
                f"opls-pol: {molecule.name} gives labels {found}, SI Tables 7–9 expect "
                f"{dict(model.counts[species])}"
            )
        alpha_A3 = [model.alpha_A3[species][label] for label in labels]
        if model.lump_hydrogens:
            lumped = lumped_polarizabilities(molecule.elements, molecule.bonds, alpha_A3)
        else:
            lumped = [
                None if e == "H" else a for e, a in zip(molecule.elements, alpha_A3, strict=True)
            ]
        atoms = []
        drude: list[DrudeSite | None] = []
        for k, label in enumerate(labels):
            atoms.append(
                AtomParams(
                    base.atoms[k].name, label, model.charges[species][label], base.atoms[k].mass_amu
                )
            )
            a = lumped[k]
            if a is None:
                drude.append(None)
                continue
            q_d = drude_charge_magnitude_e(model.alpha_units.volume_nm3(a), model.k_drude)
            drude.append(DrudeSite(-q_d, model.k_drude, model.drude_mass_amu, model.thole_a))
        polarization = Polarization(
            model=f"{NAME}@{model.version}",
            species=species,
            thole_screening=model.thole_screening,
            thole_cutoff_nm=model.thole_cutoff_nm,
            damping=model.damping,
            damped_types=tuple(dict.fromkeys(labels)) if species in model.damped_species else (),
            species_scale=species_scale_table(model.k_lj, supplied),
        )
        return Parameterized(
            atoms=tuple(atoms),
            lj={label: model.lj[species][label] for label in dict.fromkeys(labels)},
            bonds=base.bonds,
            angles=base.angles,
            dihedrals=base.dihedrals,
            impropers=base.impropers,
            constraints=base.constraints,
            conventions=base.conventions,
            citations=model.citations + base.citations,
            source_id=f"{NAME}/{species}@{model.version}",
            coordinates_nm=base.coordinates_nm,
            description=f"{template.description} (OPLS&Pol, Wang & Wu 2026)",
            drude=tuple(drude),
            polarization=polarization,
            record={
                "source": NAME,
                "species": species,
                "labels": labels,
                "bonded_from": base.source_id,
                "transcription": dict(model.transcription),
                "licence": model.licence,
                **(
                    {
                        "unlisted_k_lj": [
                            {
                                "species": list(s.species),
                                "epsilon_scale": s.epsilon_scale,
                                "origin": s.origin,
                            }
                            for s in supplied
                        ]
                    }
                    if supplied
                    else {}
                ),
            },
        )

    @staticmethod
    def _match(model: Model, molecule: MoleculeGraph) -> tuple[str, Template, tuple[int, ...]]:
        data_set = load_set(model.base_set)
        covered = {t: sp for sp, t in model.species_template.items()}
        for name in data_set.template_names():
            template = load_template(data_set.name, name)
            mapping = find_mapping(
                template.graph.elements, template.graph.bonds, molecule.elements, molecule.bonds
            )
            if mapping is None:
                continue
            if name not in covered:
                reason = model.not_covered.get(name, "it is not part of OPLS&Pol")
                raise SourceError(
                    f"opls-pol: {molecule.name} matches the {name} template, which this source "
                    f"does not cover: {reason}"
                )
            if template.graph.formal_charge != molecule.formal_charge:
                raise SourceError(
                    f"opls-pol: {molecule.name} has formal charge {molecule.formal_charge}, "
                    f"{name} has {template.graph.formal_charge}"
                )
            template.check_pin(NAME, model.template_sha256[covered[name]])
            return covered[name], template, mapping
        raise SourceError(
            f"opls-pol: {molecule.name} ({molecule.formula()}) is none of the species this source "
            f"covers ({', '.join(model.species_template)})"
        )
