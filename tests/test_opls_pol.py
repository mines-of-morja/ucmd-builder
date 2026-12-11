"""POL-D2: the source `opls-pol` (OPLS&Pol as published, stage R0) and packages with Drude sites.

The paper is C. Wang, Q. Wu, npj Comput. Mater. 12, 248 (2026); "SI" is its Supplementary
Information. Expected numbers are written out here as printed there, so that they check the data
files as well as the code.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import tomllib
from pathlib import Path

import numpy as np
import pytest
from helpers import requires_packmol
from sample_recipes import STAMP

from ucmd_builder import package
from ucmd_builder.build import BuildError, build, type_name
from ucmd_builder.constants import COULOMB_KJMOL_NM_PER_E2
from ucmd_builder.forcefield import registry
from ucmd_builder.forcefield.api import DrudeSite, Parameterized, SourceError
from ucmd_builder.forcefield.drude import (
    drude_charge_magnitude_e,
    lumped_polarizabilities,
    polarizability_nm3,
    resolve_package,
)
from ucmd_builder.forcefield.library import load_template
from ucmd_builder.forcefield.opls_pol import OplsPolSource, data_dir, label_atoms, load_model
from ucmd_builder.forcefield.testkit import check_source
from ucmd_builder.forcefield.units import Units
from ucmd_builder.molecule import MoleculeGraph, from_smiles
from ucmd_builder.recipe import parse_recipe, to_toml

SOURCE = OplsPolSource()
BASE = Path(".")
TEMPLATES = {"EC": "EC", "EMC": "EMC", "DMC": "DMC", "Li+": "Li", "PF6-": "PF6"}
FORMAL = {"EC": 0, "EMC": 0, "DMC": 0, "Li+": 1, "PF6-": -1}

# SI Table 9: the total polarizabilities A (Å³) as printed.
PRINTED_A = {"EC": 6.599, "EMC": 9.350, "DMC": 7.468, "Li+": 0.019, "PF6-": 4.642}
# SI Table 10: K_LJ as printed.
PRINTED_K = {
    ("EC", "PF6-"): 0.3669,
    ("EC", "EC"): 0.4518,
    ("EC", "EMC"): 0.6176,
    ("DMC", "EC"): 0.6151,
    ("EMC", "PF6-"): 0.4581,
    ("EMC", "EMC"): 0.9764,
    ("DMC", "PF6-"): 0.4755,
    ("DMC", "DMC"): 0.9642,
}

# The labels of the library templates, by hand from SI Fig. 1 and the LigParGen connectivity.
LABELS = {
    "EC": {"C00": "C22", "O01": "O22", "O02": "O21", "O05": "O21", "C03": "C21", "C04": "C21"}
    | {h: "H21" for h in ("H06", "H07", "H08", "H09")},
    # H42(3)C44–C42H41(2)–O42–C41(=O41)–O43–C43H43(3)
    "EMC": {"C00": "C41", "O02": "O41", "O01": "O42", "O03": "O43"}
    | {"C05": "C42", "C04": "C43", "C06": "C44"}
    | {h: "H41" for h in ("H0A", "H0B")}
    | {h: "H42" for h in ("H07", "H08", "H09")}
    | {h: "H43" for h in ("H0C", "H0D", "H0E")},
    "DMC": {"C00": "C52", "O02": "O52", "O01": "O51", "O03": "O51", "C04": "C51", "C05": "C51"}
    | {h: "H51" for h in ("H06", "H07", "H08", "H09", "H0A", "H0B")},
    "Li+": {"Li": "Li"},
    "PF6-": {"P": "P"} | {f"F{i}": "FP" for i in range(1, 7)},
}


def graph(species: str) -> MoleculeGraph:
    return load_template("opls-aa-carbonates", TEMPLATES[species]).graph


def parameterize(species: str, **options: object) -> Parameterized:
    return SOURCE.parameterize(graph(species), options, base_dir=BASE)


# ---------------------------------------------------------------------------------------------
# Units and the Drude relation


def test_the_coulomb_constant_is_the_one_of_the_spec() -> None:
    assert math.isclose(COULOMB_KJMOL_NM_PER_E2, 138.93545764438196, rel_tol=1e-14)


def test_spring_constant_and_damping_rate_in_spec_units() -> None:
    """SI Eq. 9 is U = K_D r² (no ½) with 500 kcal mol⁻¹ Å⁻²: k = 2·500·4.184·100."""
    m = load_model()
    assert m.k_drude == 418400.0
    assert m.damping.b_per_nm == 45.0  # 4.5 Å⁻¹
    u = Units.parse({"length": "angstrom"}, "test")
    assert u.volume_nm3(1.0) == 1e-3 and u.per_nm(1.0) == 10.0


def test_the_drude_charge_against_independent_numbers() -> None:
    """Printed values of other sources. LAMMPS `real` units: q_D² · 332.06371 = α · 2K_D (SI
    Eq. 13 with the Coulomb constant it leaves out). spec/units.md §5 (0.2.0 draft): 1.735359 e
    for α = 1 Å³."""
    k = load_model().k_drude
    assert drude_charge_magnitude_e(1e-3, k) == pytest.approx(1.735359, abs=5e-7)
    for alpha_A3 in (0.019, 0.667, 2.46):
        lammps = math.sqrt(alpha_A3 * 2 * 500.0 / 332.06371)
        assert drude_charge_magnitude_e(alpha_A3 * 1e-3, k) == pytest.approx(lammps, rel=1e-7)


def test_the_drude_charge_gives_back_the_polarizability_in_a_field() -> None:
    """Physics, not algebra: a charge at 10 nm polarizes the oscillator; the energy gained is
    −½ α E² k_e⁻¹ (polarizability volume), found by minimizing the spring + Coulomb energy."""
    alpha, k = 0.667e-3, load_model().k_drude
    q = -drude_charge_magnitude_e(alpha, k)
    far = 10.0

    def energy(d: float) -> float:
        # core charge −q at 0, Drude charge q at d, unit charge at `far`; pair terms combined
        # so that the large 1/far parts cancel exactly
        return 0.5 * k * d * d + COULOMB_KJMOL_NM_PER_E2 * q * d / (far * (far - d))

    lo, hi = -1e-4, 1e-4
    for _ in range(200):  # ternary search of a convex function
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, b) if energy(a) < energy(b) else (a, hi)
    field = COULOMB_KJMOL_NM_PER_E2 / far**2
    assert energy((lo + hi) / 2) == pytest.approx(
        -0.5 * alpha * field**2 / COULOMB_KJMOL_NM_PER_E2, rel=1e-4
    )


def test_unphysical_oscillators_are_refused() -> None:
    for alpha, k in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0)):
        with pytest.raises(SourceError, match="α > 0 and k > 0"):
            drude_charge_magnitude_e(alpha, k)


def test_hydrogen_polarizabilities_go_to_the_heavy_atom() -> None:
    bonds = [(0, 1), (1, 2), (1, 3)]
    assert lumped_polarizabilities(["H", "C", "H", "O"], bonds, [1, 10, 2, 5]) == [
        None, 13.0, None, 5.0,
    ]  # fmt: skip
    with pytest.raises(SourceError, match="one bond to a heavy atom"):
        lumped_polarizabilities(["H", "H"], [(0, 1)], [1, 1])


# ---------------------------------------------------------------------------------------------
# The data and the labels


def test_the_data_files_are_the_transcription_that_source_toml_names() -> None:
    doc = tomllib.loads((data_dir() / "source.toml").read_text(encoding="utf-8"))
    for file, key in (("parameters.json", "parameters_sha256"), ("lj.json", "lj_sha256")):
        digest = hashlib.sha256((data_dir() / file).read_bytes()).hexdigest()
        assert digest == doc["transcription"][key], file


@pytest.mark.parametrize("species", TEMPLATES)
def test_every_atom_has_the_label_of_the_paper(species: str) -> None:
    template = load_template("opls-aa-carbonates", TEMPLATES[species])
    names = [a.name for a in template.parameters.atoms]
    labels = label_atoms(species, template.graph.elements, template.graph.bonds)
    assert dict(zip(names, labels, strict=True)) == LABELS[species]


@pytest.mark.parametrize("species", TEMPLATES)
def test_parameters_do_not_depend_on_the_atom_order(species: str) -> None:
    g = graph(species)
    reference = parameterize(species)
    rng = random.Random(7)
    for _ in range(10):
        order = list(range(g.n_atoms))
        rng.shuffle(order)  # new atom k is old atom order[k]
        new = {old: k for k, old in enumerate(order)}
        shuffled = MoleculeGraph.make(
            species,
            [g.elements[o] for o in order],
            [(new[i], new[j]) for i, j in g.bonds],
            [g.formal_charges[o] for o in order],
        )
        p = SOURCE.parameterize(shuffled, {}, base_dir=BASE)
        assert [a.type for a in p.atoms] == [reference.atoms[o].type for o in order]
        assert p.drude == tuple(reference.drude[o] for o in order)
        # every bond still joins the atoms it joined: label pair -> bonded parameters
        assert all(tuple(sorted(b.atoms)) in shuffled.bonds for b in p.bonds)


def test_smiles_molecules_get_the_same_parameters() -> None:
    for smiles, species in (("CCOC(=O)OC", "EMC"), ("O=C1OCCO1", "EC"), ("COC(=O)OC", "DMC"),
                            ("[Li+]", "Li+"), ("F[P-](F)(F)(F)(F)F", "PF6-")):  # fmt: skip
        p = SOURCE.parameterize(from_smiles(smiles, species), {}, base_dir=BASE)
        expected = sorted((a.type, a.charge_e) for a in parameterize(species).atoms)
        assert sorted((a.type, a.charge_e) for a in p.atoms) == expected


def test_emc_methyl_groups_follow_si_fig_1() -> None:
    """Second reading: H43 sits on the O–CH₃, H42 on the ethyl CH₃; group charges +0.249, −0.031."""
    p = parameterize("EMC")
    q = {a.type: a.charge_e for a in p.atoms}
    assert q["C43"] + 3 * q["H43"] == pytest.approx(0.2486, abs=1e-9)
    assert q["C44"] + 3 * q["H42"] == pytest.approx(-0.0309, abs=1e-9)
    neighbors = graph("EMC").neighbors()
    for k, atom in enumerate(p.atoms):
        if atom.type in ("H42", "H43"):
            assert p.atoms[neighbors[k][0]].type == {"H42": "C44", "H43": "C43"}[atom.type]


# ---------------------------------------------------------------------------------------------
# The parameters


@pytest.mark.parametrize("species", TEMPLATES)
def test_source_passes_the_test_kit(species: str) -> None:
    (report,) = check_source(SOURCE, [graph(species)], {}, base_dir=BASE)
    assert report.ok, str(report)


@pytest.mark.parametrize("species", TEMPLATES)
def test_net_charge_is_the_formal_charge(species: str) -> None:
    """Neutral or ±1 to 5e-4 e (the printed precision); in fact the printed charges add up."""
    net = parameterize(species).net_charge_e
    assert abs(net - FORMAL[species]) < 5e-4
    assert abs(net - FORMAL[species]) < 1e-12


@pytest.mark.parametrize("species", TEMPLATES)
def test_polarizabilities_add_up_to_the_printed_totals(species: str) -> None:
    """Σ k_e q_D²/k over the Drude sites against A of SI Table 9. Each α and A is printed to
    0.001 Å³, so the two may differ by the rounding of Σ n α plus that of A and no more."""
    p = parameterize(species)
    total = sum(polarizability_nm3(d.charge_e, d.k_kjmol_nm2) for d in p.drude if d) * 1e3
    assert abs(total - PRINTED_A[species]) <= 0.0005 * (len(p.atoms) + 1) + 1e-9
    assert load_model().totals_A3[species] == PRINTED_A[species]


def test_drude_sites_sit_on_every_heavy_atom_with_the_constants_of_the_paper() -> None:
    for species in TEMPLATES:
        p = parameterize(species)
        for element, site in zip(graph(species).elements, p.drude, strict=True):
            assert (site is None) == (element == "H")
            if site is not None:
                assert site.charge_e < 0.0
                assert (site.k_kjmol_nm2, site.mass_amu, site.thole_a) == (418400.0, 0.4, 2.6)
    # a hydrogen-free atom and a lumped CH2, through the spec's relation
    ec = {
        a.type: d for a, d in zip(parameterize("EC").atoms, parameterize("EC").drude, strict=True)
    }
    for label, alpha_A3 in (("O22", 0.667), ("C21", 1.495 + 2 * 0.134)):
        site = ec[label]
        assert polarizability_nm3(site.charge_e, site.k_kjmol_nm2) * 1e3 == pytest.approx(alpha_A3)


def test_lennard_jones_is_the_papers_and_the_carbonates_match_our_packages() -> None:
    """SI Fig. 2. For EC, EMC and DMC it is exactly the LJ of `opls-aa-carbonates` (so "same
    family" holds atom by atom); Li+ is Dang's; PF6- differs from CL&P in the last digit."""
    for species in ("EC", "EMC", "DMC"):
        base = load_template("opls-aa-carbonates", species).parameters
        p = parameterize(species)
        for a, b in zip(p.atoms, base.atoms, strict=True):
            assert a.mass_amu == b.mass_amu
            assert p.lj[a.type].sigma_nm == pytest.approx(base.lj[b.type].sigma_nm, rel=1e-12)
            assert p.lj[a.type].epsilon_kjmol == pytest.approx(
                base.lj[b.type].epsilon_kjmol, rel=1e-12
            )
    li = parameterize("Li+").lj["Li"]
    assert li.sigma_nm == pytest.approx(0.1506) and li.epsilon_kjmol == pytest.approx(0.165 * 4.184)
    pf6 = parameterize("PF6-").lj
    assert pf6["P"].sigma_nm == pytest.approx(0.374) and pf6["P"].epsilon_kjmol == pytest.approx(
        0.8368
    )
    assert pf6["FP"].sigma_nm == pytest.approx(0.3118)  # CL&P: 0.312
    assert pf6["FP"].epsilon_kjmol == pytest.approx(0.061 * 4.184)  # CL&P: 0.2552


@pytest.mark.parametrize("species", TEMPLATES)
def test_bonded_terms_are_those_of_the_base_set(species: str) -> None:
    base = load_template("opls-aa-carbonates", TEMPLATES[species]).parameters
    p = parameterize(species)
    for kind in ("bonds", "angles", "dihedrals", "impropers"):
        assert getattr(p, kind) == getattr(base, kind)
    assert p.conventions.same_physics(base.conventions)


# ---------------------------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize(
    ("smiles", "name"), [("O=C1OC=CO1", "VC"), ("CC1COC(=O)O1", "PC"), ("O=C1OCC(F)O1", "FEC")]
)
def test_molecules_that_are_not_covered_are_refused(smiles: str, name: str) -> None:
    with pytest.raises(SourceError, match=r"does not cover: .*OPLS&Pol") as e:
        SOURCE.parameterize(from_smiles(smiles, "X"), {}, base_dir=BASE)
    assert f"matches the {name} template" in str(e.value)


def test_unknown_molecules_and_options_are_refused() -> None:
    with pytest.raises(SourceError, match="none of the species"):
        SOURCE.parameterize(from_smiles("O", "water"), {}, base_dir=BASE)
    with pytest.raises(SourceError, match="unknown option"):
        parameterize("EC", set="opls-aa-carbonates")


def test_charges_of_a_polarizable_model_are_not_scaled() -> None:
    with pytest.raises(SourceError, match="not defined"):
        parameterize("Li+").with_charges_scaled(0.75)


# ---------------------------------------------------------------------------------------------
# The K_LJ table

PF6_PAIR = {"species": ["PF6-", "PF6-"], "epsilon_scale": 1.0, "reason": "a value for tests only"}


def scales(species: list[str], **options: object) -> dict[tuple[str, str], float]:
    resolved = resolve_package([(s, parameterize(s, **options)) for s in species], type_name)
    assert resolved is not None
    return {
        tuple(sorted(e["molecule_types"])): e["epsilon_scale"] for e in resolved.lj_species_scale
    }


def test_the_k_lj_table_is_the_printed_one_and_li_is_unscaled() -> None:
    table = {s.species: s.epsilon_scale for s in load_model().k_lj}
    li = {tuple(sorted(("Li+", s))): 1.0 for s in TEMPLATES}
    assert table == PRINTED_K | li


def test_k_lj_does_not_depend_on_the_order_of_the_components() -> None:
    species = ["Li+", "PF6-", "EC", "EMC"]
    first = scales(species, unlisted_k_lj=[PF6_PAIR])
    assert len(first) == 10  # every unordered pair of four molecule types
    assert first == scales(species[::-1], unlisted_k_lj=[PF6_PAIR])
    assert first[("EC", "EMC")] == 0.6176 and first[("PF6-", "PF6-")] == 1.0


@pytest.mark.parametrize("species", [["Li+", "PF6-", "EC"], ["EMC", "DMC"]])
def test_a_pair_the_paper_does_not_print_stops_the_build(species: list[str]) -> None:
    with pytest.raises(SourceError, match=r"no K_LJ for the species pair .*unlisted_k_lj"):
        scales(species)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (PF6_PAIR | {"species": ["EC", "EMC"]}, "printed by the source"),
        (PF6_PAIR | {"species": ["EC", "VC"]}, "must be two of"),
        (PF6_PAIR | {"reason": " "}, "must say why"),
        (PF6_PAIR | {"epsilon_scale": -0.1}, "≥ 0"),
        ({"species": ["PF6-", "PF6-"], "epsilon_scale": 1.0}, "needs exactly"),
    ],
)
def test_supplied_k_lj_is_checked(entry: dict, message: str) -> None:
    with pytest.raises(SourceError, match=message):
        parameterize("EC", unlisted_k_lj=[entry])


def test_a_package_is_polarizable_as_a_whole_and_from_one_model() -> None:
    fixed = load_template("opls-aa-carbonates", "EC").parameters
    assert resolve_package([("EC", fixed)], type_name) is None
    with pytest.raises(SourceError, match="mixing polarizable and fixed-charge"):
        resolve_package([("EC", fixed), ("EMC", parameterize("EMC"))], type_name)
    other = parameterize("EMC", unlisted_k_lj=[PF6_PAIR])
    with pytest.raises(SourceError, match="different polarizable models or options"):
        resolve_package([("EC", parameterize("EC")), ("EMC", other)], type_name)


# ---------------------------------------------------------------------------------------------
# Packages

RECIPE = """
format = "ucmd-build"
version = "0.1"
name = "opls-pol-test"
seed = 20261209

[forcefield]
source = "opls-pol"
# A value for tests only: the paper does not print this pair, and the author has not chosen one.
unlisted_k_lj = [{{ species = ["PF6-", "PF6-"], epsilon_scale = 1.0, reason = "tests only" }}]

[[component]]
name = "Li"
molecule = {{ smiles = "[Li+]" }}
count = {ions}

[[component]]
name = "PF6"
molecule = {{ smiles = "F[P-](F)(F)(F)(F)F" }}
count = {ions}

[[component]]
name = "EC"
molecule = {{ smiles = "O=C1OCCO1" }}
count = {ec}

[[component]]
name = "EMC"
molecule = {{ library = "EMC", set = "opls-aa-carbonates" }}
count = {emc}

[box]
length_nm = {box}

[packing]
method = "{method}"
tolerance_nm = 0.2
"""
SMALL = RECIPE.format(ions=2, ec=4, emc=6, box=2.2, method="insertion")


def build_and_write(text: str, tmp_path: Path) -> tuple[Path, dict]:
    built = build(parse_recipe(text, path=tmp_path / "build.toml"))
    out = package.write_package(built, tmp_path / "out.ucsys", created_utc=STAMP)
    return out, json.loads((out / "system.json").read_text(encoding="utf-8"))


def check_document(doc: dict) -> None:
    """What every package of this source must satisfy, counted from the document itself."""
    assert doc["spec_version"] == "0.2.0"
    assert doc["atom_count"] == sum(
        c["count"] * len(doc["molecule_types"][c["molecule_type"]]["atoms"])
        for c in doc["components"]
    )  # Drude particles are not atoms
    for mt in doc["molecule_types"].values():
        assert sum(a["charge_e"] for a in mt["atoms"]) == pytest.approx(
            mt["formal_charge_e"], abs=1e-12
        )
        for atom in mt["atoms"]:
            assert ("drude" in atom) == (atom["element"] != "H")
    assert doc["forcefield"]["drude"] == {
        "thole_screening": "all-drude-pairs",
        "thole_cutoff_nm": 1.2,
        "damping": [
            {
                "form": "tang-toennies",
                "core_types": ["Li.Li"],
                "b_per_nm": 45.0,
                "c": 1.0,
                "order": 4,
            }
        ],
    }
    assert {tuple(e["molecule_types"]): e["epsilon_scale"]
            for e in doc["forcefield"]["lj_species_scale"]} == {
        ("Li", "Li"): 1.0, ("Li", "PF6"): 1.0, ("Li", "EC"): 1.0, ("Li", "EMC"): 1.0,
        ("PF6", "PF6"): 1.0, ("PF6", "EC"): 0.3669, ("PF6", "EMC"): 0.4581,
        ("EC", "EC"): 0.4518, ("EC", "EMC"): 0.6176, ("EMC", "EMC"): 0.9764,
    }  # fmt: skip


def test_a_small_electrolyte_package(tmp_path: Path) -> None:
    out, doc = build_and_write(SMALL, tmp_path)
    check_document(doc)
    (o22,) = [a for a in doc["molecule_types"]["EC"]["atoms"] if a["type"] == "EC.O22"]
    assert (o22["charge_e"], o22["mass_amu"]) == (-0.6461, 15.999)  # q' and the total mass
    assert o22["drude"] == {
        "charge_e": pytest.approx(-math.sqrt(0.667 * 1000 / 332.06371), rel=1e-7),
        "k_kjmol_nm2": 418400.0,
        "mass_amu": 0.4,
        "thole_a": 2.6,
    }
    record = doc["provenance"]["polarization"]
    assert record["model"] == "opls-pol@1"
    origins = {tuple(e["molecule_types"]): e["origin"] for e in record["lj_species_scale"]}
    assert origins[("EC", "EMC")] == "OPLS&Pol SI Table 10"
    assert origins[("PF6", "PF6")].endswith("supplied by the recipe: tests only")
    assert any(c.get("doi") == "10.1038/s41524-026-02118-6" for c in doc["provenance"]["sources"])
    # the arrays hold the atoms only
    assert np.load(out / "positions.npy").shape == (doc["atom_count"], 3)


@pytest.mark.slow
@requires_packmol
def test_the_1M_box_of_the_m1_model(tmp_path: Path) -> None:
    """47 LiPF6, 168 EC, 332 EMC in 4.27 nm: the 7036-atom box of the M1 control (trial T2)."""
    text = RECIPE.format(ions=47, ec=168, emc=332, box=4.27, method="packmol")
    _, doc = build_and_write(text, tmp_path)
    check_document(doc)
    assert doc["atom_count"] == 7036
    counts = {c["molecule_type"]: c["count"] for c in doc["components"]}
    drude = {t: sum("drude" in a for a in mt["atoms"]) for t, mt in doc["molecule_types"].items()}
    assert drude == {"Li": 1, "PF6": 7, "EC": 6, "EMC": 7}
    assert sum(counts[t] * n for t, n in drude.items()) == 3708  # Drude particles of the box


def test_fixed_charge_packages_do_not_change(tmp_path: Path) -> None:
    text = SMALL.replace('source = "opls-pol"', 'source = "library"\nset = "opls-aa-carbonates"')
    text = "\n".join(line for line in text.splitlines() if not line.startswith("unlisted_k_lj"))
    _, doc = build_and_write(text, tmp_path)
    assert doc["spec_version"] == "0.1.0" and "polarization" not in doc["provenance"]
    assert not {"drude", "lj_species_scale"} & set(doc["forcefield"])


def test_refusals_of_the_build(tmp_path: Path) -> None:
    def fails(text: str, message: str) -> None:
        with pytest.raises(BuildError, match=message):
            build(parse_recipe(text, path=tmp_path / "build.toml"))

    fails(SMALL.replace("[[component]]", "[[component]]\ncharge_scale = 0.75", 1), "not defined")
    without = "\n".join(x for x in SMALL.splitlines() if not x.startswith("unlisted_k_lj"))
    fails(without, "no K_LJ for the species pair PF6-–PF6-")
    fails(
        SMALL.replace('molecule = { library = "EMC", set = "opls-aa-carbonates" }',
                      'molecule = { library = "VC", set = "opls-aa-carbonates" }'),
        "VC.*not part of OPLS&Pol",
    )  # fmt: skip
    mixed = SMALL.replace(
        '[[component]]\nname = "EC"',
        '[[component]]\nforcefield = { source = "library", set = "opls-aa-carbonates" }\n'
        'name = "EC"',
    )
    fails(mixed, "mixing polarizable and fixed-charge")


def test_the_recipe_option_survives_the_round_trip(tmp_path: Path) -> None:
    recipe = parse_recipe(SMALL)
    assert parse_recipe(to_toml(recipe)) == recipe


def test_the_source_is_registered() -> None:
    assert "opls-pol" in registry.available()
    assert isinstance(registry.get("opls-pol"), OplsPolSource)


def test_the_validator_checks_the_drude_keys(tmp_path: Path) -> None:
    """The package goes through ucmd-spec as it is, Drude keys included."""
    out, doc = build_and_write(SMALL, tmp_path)
    package.validate(out)

    def fails(change: dict, code: str) -> None:
        (out / "system.json").write_text(json.dumps(change), encoding="utf-8")
        with pytest.raises(BuildError, match=code):
            package.validate(out)

    fails({**doc, "spec_version": "0.1.0"}, "E_SCHEMA")
    bad = copy.deepcopy(doc)
    del bad["forcefield"]["drude"]
    fails(bad, "E_DRUDE")
    bad = copy.deepcopy(doc)
    bad["molecule_types"]["EC"]["atoms"][0]["drude"]["mass_amu"] = 16.0
    fails(bad, "E_DRUDE")
    bad = copy.deepcopy(doc)
    bad["forcefield"]["lj_species_scale"].append(
        {"molecule_types": ["EMC", "EC"], "epsilon_scale": 1.0}
    )
    fails(bad, "E_SPECIES_SCALE")


def test_the_test_kit_checks_drude_sites() -> None:
    from dataclasses import replace

    from ucmd_builder.forcefield.testkit import check_parameters

    p = parameterize("EC")
    g = graph("EC")
    for bad, message in (
        (replace(p, drude=p.drude[:-1]), "Drude entries"),
        (replace(p, polarization=None), "package-wide"),
        (replace(p, drude=(DrudeSite(-1.0, 1000.0, 0.4, 2.6), *p.drude[1:])), "outside"),
        (replace(p, drude=(DrudeSite(-1.0, 418400.0, 99.0, 2.6), *p.drude[1:])), "Drude mass"),
        (replace(p, drude=None), "without Drude particles"),
    ):
        assert any(message in e for e in check_parameters(g, bad).errors), message
