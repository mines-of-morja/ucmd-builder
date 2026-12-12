"""POL-D6: the source `qm-pol` (stage R1, our QM), on the stated fixture.

The R1 QM results do not exist yet (they are queued in UnitcellMD tools/qm). Until they do, the
source is tested on `tests/data/qm_pol_fixture.json`, which `tests/data/make_qm_pol_fixture.py`
writes and documents: R0's printed numbers for EC, DMC, EMC, Li+, PF6- and smoke-level QM for VC,
in the parameter-file format. It is a fixture, not R1.
"""

from __future__ import annotations

import copy
import json
import math
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pytest
from sample_recipes import STAMP

from ucmd_builder import package
from ucmd_builder.build import BuildError, build, type_name
from ucmd_builder.forcefield import registry
from ucmd_builder.forcefield.api import Parameterized, SourceError
from ucmd_builder.forcefield.drude import polarizability_nm3, resolve_package
from ucmd_builder.forcefield.library import load_template
from ucmd_builder.forcefield.opls_pol import load_model as load_r0
from ucmd_builder.forcefield.qm_pol import QmPolSource, load_info
from ucmd_builder.forcefield.testkit import check_source
from ucmd_builder.molecule import MoleculeGraph, from_smiles
from ucmd_builder.recipe import parse_recipe

SOURCE = QmPolSource()
DATA = Path(__file__).resolve().parent / "data"
FIXTURE = DATA / "qm_pol_fixture.json"
TARGET = ["EC", "DMC", "EMC", "VC", "Li", "PF6"]
FORMAL = {"EC": 0, "DMC": 0, "EMC": 0, "VC": 0, "Li": 1, "PF6": -1}


def graph(species: str) -> MoleculeGraph:
    return load_template("opls-aa-carbonates", species).graph


def parameterize(species: str, params: Path = FIXTURE, **options: object) -> Parameterized:
    return SOURCE.parameterize(graph(species), {"params": str(params), **options}, base_dir=DATA)


def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def write(tmp_path: Path, doc: dict) -> Path:
    p = tmp_path / "params.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_the_source_is_registered() -> None:
    assert isinstance(registry.get("qm-pol"), QmPolSource)


def test_without_a_parameter_file_every_molecule_is_refused() -> None:
    """No R1 file is shipped before the QM has run: no silent fallback to R0 or OPLS-AA."""
    with pytest.raises(SourceError, match="no parameter file"):
        SOURCE.parameterize(graph("EC"), {}, base_dir=DATA)


@pytest.mark.parametrize("species", TARGET)
def test_source_passes_the_test_kit(species: str) -> None:
    (report,) = check_source(SOURCE, [graph(species)], {"params": str(FIXTURE)}, base_dir=DATA)
    assert report.ok, str(report)


@pytest.mark.parametrize("species", TARGET)
def test_net_charge_is_the_formal_charge(species: str) -> None:
    p = parameterize(species)
    assert p.net_charge_e == pytest.approx(FORMAL[species], abs=1e-4)


@pytest.mark.parametrize("species", TARGET)
def test_drude_polarizabilities_add_up_to_the_molecular_alpha_of_the_file(species: str) -> None:
    """Σ α of the Drude sites, recovered from q_D and k, is the file's molecular A (the QM A)."""
    p = parameterize(species)
    total_nm3 = sum(polarizability_nm3(d.charge_e, d.k_kjmol_nm2) for d in p.drude if d is not None)
    assert total_nm3 * 1e3 == pytest.approx(fixture()["species"][species]["A_A3"], abs=1e-6)
    for d, e in zip(p.drude, graph(species).elements, strict=True):
        assert (d is None) == (e == "H")


@pytest.mark.parametrize("species", TARGET)
def test_charges_are_the_files_per_template_atom_name(species: str) -> None:
    p = parameterize(species)
    q = {a["name"]: a["q_e"] for a in fixture()["species"][species]["atoms"]}
    assert {a.name: a.charge_e for a in p.atoms} == q


def test_parameters_do_not_depend_on_the_atom_order() -> None:
    g = graph("EMC")
    reference = parameterize("EMC")
    rng = np.random.default_rng(3)
    order = [int(i) for i in rng.permutation(g.n_atoms)]  # new atom k is old atom order[k]
    new = {old: k for k, old in enumerate(order)}
    shuffled = MoleculeGraph.make(
        "EMC",
        [g.elements[o] for o in order],
        [(new[i], new[j]) for i, j in g.bonds],
        [g.formal_charges[o] for o in order],
    )
    p = SOURCE.parameterize(shuffled, {"params": str(FIXTURE)}, base_dir=DATA)
    # symmetry-equivalent atoms (the H of one CH3) may swap names; charge and mass may not
    key = [(a.charge_e, a.mass_amu) for a in p.atoms]
    assert key == [(reference.atoms[o].charge_e, reference.atoms[o].mass_amu) for o in order]
    assert p.drude == tuple(reference.drude[o] for o in order)


def test_smiles_molecules_get_the_template_parameters() -> None:
    vc = from_smiles("O=C1OC=CO1", "VC")
    p = SOURCE.parameterize(vc, {"params": str(FIXTURE)}, base_dir=DATA)
    assert p.net_charge_e == pytest.approx(0.0, abs=1e-4)
    assert p.polarization is not None and p.polarization.species == "VC"


def test_form_constants_lj_and_bonded_terms_are_inherited() -> None:
    """Design §1: everything but q', α, K_LJ and the Li+ overrides stays as it was: Drude
    constants and damping from opls-pol (R0), LJ and bonded terms of the base set, Dang's Li+."""
    r0 = load_r0()
    ec = parameterize("EC")
    base = load_template("opls-aa-carbonates", "EC").parameters
    assert {d.k_kjmol_nm2 for d in ec.drude if d} == {r0.k_drude}
    assert {d.mass_amu for d in ec.drude if d} == {r0.drude_mass_amu}
    assert {d.thole_a for d in ec.drude if d} == {r0.thole_a}
    assert dict(ec.lj) == dict(base.lj)
    assert ec.bonds == base.bonds and ec.dihedrals == base.dihedrals
    li = parameterize("Li")
    assert list(li.lj.values()) == [r0.lj["Li+"]["Li"]]
    assert li.polarization.damping == r0.damping and li.polarization.damped_types == ("Li",)
    assert ec.polarization.damped_types == ()


def test_species_without_data_are_refused() -> None:
    with pytest.raises(SourceError, match="no data for it"):
        parameterize("PC")  # a template of the base set, not in the file
    doc = fixture()
    del doc["species"]["VC"]
    doc["k_lj"] = [k for k in doc["k_lj"] if "VC" not in k["species"]]
    with pytest.raises(SourceError, match="no data for it"):
        SOURCE.parameterize(graph("VC"), {"params": str(write_tmp(doc))}, base_dir=DATA)
    with pytest.raises(SourceError, match="matches no template"):
        SOURCE.parameterize(from_smiles("O", "water"), {"params": str(FIXTURE)}, base_dir=DATA)


def write_tmp(doc: dict) -> Path:
    import tempfile

    d = Path(tempfile.mkdtemp())
    return write(d, doc)


def _broken(change) -> dict:
    doc = copy.deepcopy(fixture())
    change(doc)
    return doc


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(format="other"), "format"),
        (lambda d: d["species"]["EC"]["atoms"][0].update(q_e=1.0), "Σ q'"),
        (lambda d: d["species"]["VC"]["atoms"][0].update(alpha_A3=9.0), "Σ alpha_A3"),
        (lambda d: d["species"]["EC"].update(A_A3=1.0), "Σ alpha"),
        (
            lambda d: d["k_lj"].append(
                {"species": ["EC", "XX"], "K": 1.0, "class": "x", "origin": "x"}
            ),
            "species without data",
        ),
        (lambda d: d["k_lj"][0].update(K=float("nan")), "K_LJ of"),
        (lambda d: d["k_lj"].append(dict(d["k_lj"][1])), "printed twice"),
        (lambda d: d["li_pair_overrides"][0].update(atoms=["Li", "O99"]), "unknown atom"),
    ],
)
def test_a_broken_parameter_file_is_refused(tmp_path: Path, change, message: str) -> None:
    with pytest.raises(SourceError, match=message):
        parameterize("EC", write(tmp_path, _broken(change)))


def test_the_k_lj_table_is_symmetric_and_complete_for_the_target() -> None:
    """Every species pair of the Gruber electrolyte, EMC–DMC and every VC pair included, is in
    the package's K_LJ table, once, whatever the order of the components."""
    mols = [(sp, parameterize(sp)) for sp in TARGET]
    fwd = resolve_package(mols, type_name)
    rev = resolve_package(mols[::-1], type_name)
    assert fwd is not None and rev is not None

    def table(pp):
        out = {}
        for e in pp.lj_species_scale:
            key = frozenset(e["molecule_types"])
            assert key not in out
            out[key] = e["epsilon_scale"]
        return out

    t = table(fwd)
    assert t == table(rev)
    pairs = {frozenset(p) for p in combinations_with_replacement(TARGET, 2)}
    assert set(t) == pairs and len(t) == 21
    for key in (frozenset(("EMC", "DMC")), *(frozenset(("VC", s)) for s in TARGET)):
        assert 0.0 < t[key] <= 1.0
    for s in TARGET:
        assert t[frozenset(("Li", s))] == 1.0


def test_a_pair_missing_from_the_file_stops_the_build(tmp_path: Path) -> None:
    doc = _broken(
        lambda d: d.update(k_lj=[k for k in d["k_lj"] if set(k["species"]) != {"VC", "PF6"}])
    )
    p = write(tmp_path, doc)
    mols = [(sp, parameterize(sp, p)) for sp in ("VC", "PF6")]
    with pytest.raises(SourceError, match="no K_LJ for the species pair PF6–VC"):
        resolve_package(mols, type_name)


def test_li_overrides_become_package_pair_overrides() -> None:
    mols = [(sp, parameterize(sp)) for sp in ("Li", "EC", "DMC")]
    pp = resolve_package(mols, type_name)
    o_type = next(a.type for a in parameterize("EC").atoms if a.name == "O01")
    (ov,) = pp.pair_overrides
    assert ov["types"] == ["Li.Li", f"EC.{o_type}"]
    entry = fixture()["li_pair_overrides"][0]
    assert ov["sigma_nm"] == pytest.approx(entry["sigma"] / 10.0, rel=1e-12)
    assert ov["epsilon_kjmol"] == pytest.approx(entry["epsilon"] * 4.184, rel=1e-12)
    # without EC in the package the override is not written
    assert (
        resolve_package([(sp, parameterize(sp)) for sp in ("Li", "DMC")], type_name).pair_overrides
        == []
    )


def test_fixed_charge_mode_has_the_same_charges_and_no_drude() -> None:
    pol, fixed = parameterize("VC"), parameterize("VC", fixed_charge=True)
    assert fixed.drude is None and fixed.polarization is None
    assert [a.charge_e for a in fixed.atoms] == [a.charge_e for a in pol.atoms]
    with pytest.raises(SourceError, match="fixed_charge"):
        parameterize("VC", fixed_charge="yes")


def test_unknown_options_are_refused() -> None:
    with pytest.raises(SourceError, match="unknown option"):
        parameterize("EC", charges="cm5")


def test_source_toml_covers_every_target_species() -> None:
    info = load_info()
    assert set(TARGET) <= set(info.species_template)
    assert info.params_format == "ucmd-qm-pol-params" and info.params_version == 1


RECIPE = """
format = "ucmd-build"
version = "0.1"
name = "qm-pol-fixture"
seed = 20261212

[forcefield]
source = "qm-pol"
params = "{params}"

[[component]]
name = "Li"
molecule = {{ smiles = "[Li+]" }}
count = 2

[[component]]
name = "PF6"
molecule = {{ smiles = "F[P-](F)(F)(F)(F)F" }}
count = 2

[[component]]
name = "EC"
molecule = {{ smiles = "O=C1OCCO1" }}
count = 3

[[component]]
name = "DMC"
molecule = {{ library = "DMC", set = "opls-aa-carbonates" }}
count = 2

[[component]]
name = "EMC"
molecule = {{ library = "EMC", set = "opls-aa-carbonates" }}
count = 2

[[component]]
name = "VC"
molecule = {{ smiles = "O=C1OC=CO1" }}
count = 1

[box]
length_nm = 2.4

[packing]
method = "insertion"
tolerance_nm = 0.2
"""


def test_a_package_of_the_target_electrolyte_on_the_fixture(tmp_path: Path) -> None:
    """All six species in one package; it passes the spec validator (write_package checks)."""
    text = RECIPE.format(params=FIXTURE.as_posix())
    built = build(parse_recipe(text, path=tmp_path / "build.toml"))
    out = package.write_package(built, tmp_path / "out.ucsys", created_utc=STAMP)
    doc = json.loads((out / "system.json").read_text(encoding="utf-8"))
    assert doc["spec_version"] == "0.2.0"
    scales = doc["forcefield"]["lj_species_scale"]
    assert len(scales) == 21
    overrides = doc["forcefield"]["pair_overrides"]
    assert len(overrides) == 1 and overrides[0]["types"][0] == "Li.Li"
    for mt in doc["molecule_types"].values():
        assert sum(a["charge_e"] for a in mt["atoms"]) == pytest.approx(
            mt["formal_charge_e"], abs=1e-4
        )
    assert doc["provenance"]["polarization"]["pair_overrides"][0]["citation"].startswith("FIXTURE")
    assert math.isfinite(np.load(out / "positions.npy").sum())


def test_a_recipe_override_of_the_same_pair_is_refused(tmp_path: Path) -> None:
    o_type = next(a.type for a in parameterize("EC").atoms if a.name == "O01")
    text = (
        RECIPE.format(params=FIXTURE.as_posix())
        + f"""
[[pair_override]]
types = ["Li.Li", "EC.{o_type}"]
sigma_nm = 0.2
epsilon_kjmol = 0.5
citation = "test"
"""
    )
    with pytest.raises(BuildError, match="the source already sets this pair"):
        build(parse_recipe(text, path=tmp_path / "build.toml"))
