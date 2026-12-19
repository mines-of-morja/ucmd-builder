"""A package with the positions and cell of another package (`ucmd-build positions`).

The start state of polarizable runs (UnitcellMD issue #74): no engine minimizes a package with
Drude particles, so the polarizable package takes the positions of its minimized fixed-charge
twin (`match="names"`), or of another model's equilibrated box whose molecule types order their
atoms differently (`match="graph"`; PF6⁻ is P-first in the library template, F-first from SMILES).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sample_recipes import STAMP

from ucmd_builder.build import build
from ucmd_builder.cli import main
from ucmd_builder.package import write_package
from ucmd_builder.positions import PositionsError, match_atoms, positions_from
from ucmd_builder.recipe import parse_recipe

POLARIZABLE = """
format = "ucmd-build"
version = "0.1"
name = "r0-small"
seed = 7

[forcefield]
source = "opls-pol"
unlisted_k_lj = [{ species = ["PF6-", "PF6-"], epsilon_scale = 1.0, reason = "tests only" }]

[[component]]
name = "Li"
molecule = { smiles = "[Li+]" }
count = 2

[[component]]
name = "PF6"
molecule = { smiles = "F[P-](F)(F)(F)(F)F" }
count = 2

[[component]]
name = "EC"
molecule = { smiles = "O=C1OCCO1" }
count = 4

[[component]]
name = "EMC"
molecule = { library = "EMC", set = "opls-aa-carbonates" }
count = 6

[box]
length_nm = 2.2

[packing]
method = "insertion"
tolerance_nm = 0.2
"""
# The fixed-charge twin of C0: the same recipe with another source.
TWIN = POLARIZABLE.replace('source = "opls-pol"', 'source = "library"\nset = "opls-aa-carbonates"')
TWIN = "\n".join(x for x in TWIN.splitlines() if not x.startswith("unlisted_k_lj"))
# Another model's box: PF6 and EC from library templates, whose atom orders differ from SMILES.
OTHER = TWIN.replace('{ smiles = "F[P-](F)(F)(F)(F)F" }', '{ library = "PF6" }').replace(
    '{ smiles = "O=C1OCCO1" }', '{ library = "EC" }'
)


def write(text: str, path: Path) -> Path:
    built = build(parse_recipe(text, path=path.with_suffix(".toml")))
    return write_package(built, path, created_utc=STAMP)


def doc(path: Path) -> dict:
    return json.loads((path / "system.json").read_text(encoding="utf-8"))


def move(path: Path, x: np.ndarray, edge_nm: float) -> None:
    """Stand-in for a minimization or a run: other positions and another cubic cell."""
    np.save(path / "positions.npy", x)
    d = doc(path)
    d["cell_nm"] = [[edge_nm, 0.0, 0.0], [0.0, edge_nm, 0.0], [0.0, 0.0, edge_nm]]
    (path / "system.json").write_text(json.dumps(d), encoding="utf-8")


@pytest.fixture
def pol(tmp_path: Path) -> Path:
    return write(POLARIZABLE, tmp_path / "pol.ucsys")


def test_the_twins_positions_and_cell_go_into_a_copy_of_the_polarizable_package(
    pol: Path, tmp_path: Path
) -> None:
    twin = write(TWIN, tmp_path / "twin.ucsys")
    x0 = np.load(pol / "positions.npy")
    assert np.array_equal(np.load(twin / "positions.npy"), x0)  # same packing (C0 README §3.1)
    x_min = x0 + np.random.default_rng(1).normal(0.0, 0.002, x0.shape)
    move(twin, x_min, 2.21)
    np.save(pol / "velocities.npy", np.ones_like(x0))
    before = doc(pol)
    out = tmp_path / "start.ucsys"
    report = positions_from(pol, twin, out, note="the twin minimized (test)")
    assert np.array_equal(np.load(out / "positions.npy"), x_min)
    new = doc(out)
    assert new["cell_nm"] == [[2.21, 0, 0], [0, 2.21, 0], [0, 0, 2.21]]
    for key in ("spec_version", "molecule_types", "components", "forcefield", "atom_count"):
        assert new[key] == before[key], key  # the model is the polarizable package's
    assert not (out / "velocities.npy").exists()
    record = new["provenance"]["positions_from"]
    assert (record["package"], record["match"], record["remapped"]) == ("twin.ucsys", "names", {})
    assert record["note"] == "the twin minimized (test)"
    assert "the twin minimized (test)" in new["provenance"]["notes"]
    assert report.largest_bond_deviation_nm == record["largest_bond_deviation_nm"] < 0.02
    assert np.array_equal(np.load(pol / "positions.npy"), x0)  # the inputs are unchanged
    assert doc(pol) == before


def test_atom_orders_that_differ_need_match_graph_and_are_remapped(
    pol: Path, tmp_path: Path
) -> None:
    other = write(OTHER, tmp_path / "other.ucsys")
    a, b = doc(pol), doc(other)
    assert a["molecule_types"]["PF6"]["atoms"][0]["element"] == "F"
    assert b["molecule_types"]["PF6"]["atoms"][0]["element"] == "P"
    out = tmp_path / "start.ucsys"
    with pytest.raises(PositionsError, match=r"PF6 atom 0 differs.*use match graph"):
        positions_from(pol, other, out, note="test")
    assert not out.exists()
    report = positions_from(pol, other, out, note="M1-like box (test)", match="graph")
    assert set(report.remapped) == {"PF6", "EC"}
    x_src, x = np.load(other / "positions.npy"), np.load(out / "positions.npy")
    offset = 0
    for comp in a["components"]:
        ta = a["molecule_types"][comp["molecule_type"]]["atoms"]
        sa = b["molecule_types"][comp["molecule_type"]]["atoms"]
        perm = report.remapped.get(comp["molecule_type"], list(range(len(ta))))
        for _ in range(comp["count"]):
            for i, j in enumerate(perm):
                assert ta[i]["element"] == sa[j]["element"]
                assert np.array_equal(x[offset + i], x_src[offset + j])
            offset += len(ta)
    p = [x["element"] for x in a["molecule_types"]["PF6"]["atoms"]].index("P")
    assert report.remapped["PF6"][p] == 0  # the target's P takes the source's P
    assert doc(out)["provenance"]["positions_from"]["match"] == "graph"


def test_match_atoms_keeps_elements_and_bonds() -> None:
    def mt(elements: list[str], bonds: list[tuple[int, int]]) -> dict:
        atoms = [{"name": f"{e}{k}", "element": e, "mass_amu": 1.0} for k, e in enumerate(elements)]
        return {"atoms": atoms, "bonds": [{"atoms": list(b)} for b in bonds]}

    p_first = mt(["P"] + ["F"] * 6, [(0, k) for k in range(1, 7)])
    f_first = mt(["F", "P"] + ["F"] * 5, [(1, 0)] + [(1, k) for k in range(2, 7)])
    assert match_atoms(p_first, p_first) == list(range(7))
    perm = match_atoms(f_first, p_first)
    assert perm[1] == 0 and sorted(perm) == list(range(7))
    # C-O-H against O-C-H: same atoms and bond count, other graph
    with pytest.raises(PositionsError, match="keeps both elements and bonds"):
        match_atoms(mt(["C", "O", "H"], [(0, 1), (1, 2)]), mt(["C", "O", "H"], [(0, 1), (0, 2)]))
    with pytest.raises(PositionsError, match="differ in their atoms"):
        match_atoms(mt(["C", "O"], [(0, 1)]), mt(["C", "N"], [(0, 1)]))


def test_refusals(pol: Path, tmp_path: Path) -> None:
    twin = write(TWIN, tmp_path / "twin.ucsys")
    out = tmp_path / "start.ucsys"
    # a geometry that does not belong to the topology: molecules' atoms shuffled
    x = np.load(twin / "positions.npy")
    move(twin, x[np.random.default_rng(2).permutation(len(x))], 2.2)
    with pytest.raises(PositionsError, match="from its r0"):
        positions_from(pol, twin, out, note="test")
    assert not out.exists()
    move(twin, x, 2.2)
    with pytest.raises(PositionsError, match="give a note"):
        positions_from(pol, twin, out, note=" ")
    with pytest.raises(PositionsError, match="one of the inputs"):
        positions_from(pol, twin, pol, note="test", overwrite=True)
    positions_from(pol, twin, out, note="test")
    with pytest.raises(PositionsError, match="exists; use --force"):
        positions_from(pol, twin, out, note="test")
    positions_from(pol, twin, out, note="again", overwrite=True)
    fewer = write(TWIN.replace("count = 6", "count = 5"), tmp_path / "fewer.ucsys")
    with pytest.raises(PositionsError, match="components differ"):
        positions_from(pol, fewer, tmp_path / "x.ucsys", note="test")


def test_the_command_line(pol: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    other = write(OTHER, tmp_path / "other.ucsys")
    out = tmp_path / "start.ucsys"
    argv = ["positions", str(pol), "--from", str(other), "-o", str(out), "--note", "test"]
    assert main(argv) == 1
    assert "use match graph" in capsys.readouterr().err
    assert main([*argv, "--match", "graph"]) == 0
    printed = capsys.readouterr().out
    assert "atoms reordered in" in printed and "PF6" in printed
    assert main(["check", str(out)]) == 0
