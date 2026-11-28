"""X–H bond constraints added to an existing package (`ucmd-build constrain`, V-3 arm X).

spec/system-package.md §3: "Run protocols may add more constraints (e.g. all bonds to H)". The
builder owns the package, so the transform lives here: every bond between a hydrogen and another
atom gets a constraint at the bond's r0, and each hydrogen is moved along its bond onto that
length, so the package satisfies its constraints exactly.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sample_recipes import ELECTROLYTE, STAMP

from ucmd_builder.build import build
from ucmd_builder.cli import main
from ucmd_builder.constrain import ConstrainError, constrain_h_bonds
from ucmd_builder.package import write_package
from ucmd_builder.recipe import parse_recipe


@pytest.fixture
def package(tmp_path: Path) -> Path:
    recipe = parse_recipe(ELECTROLYTE.replace("{method}", "insertion"), path=tmp_path / "b.toml")
    out = write_package(build(recipe), tmp_path / "in.ucsys", created_utc=STAMP)
    (out / "velocities.npy").unlink(
        missing_ok=True
    )  # as tools/study/package_from_run.py writes them
    return out


def _min_image(d: np.ndarray, cell: np.ndarray) -> np.ndarray:
    box = np.diag(cell)
    return d - box * np.round(d / box)


def _global_bonds(doc: dict) -> list[tuple[int, int, dict, dict, dict]]:
    out, offset = [], 0
    for comp in doc["components"]:
        mt = doc["molecule_types"][comp["molecule_type"]]
        for _ in range(comp["count"]):
            for b in mt["bonds"]:
                i, j = b["atoms"]
                out.append((offset + i, offset + j, b, mt["atoms"][i], mt["atoms"][j]))
            offset += len(mt["atoms"])
    return out


def test_every_x_h_bond_is_constrained_at_r0_and_the_geometry_fits(
    package: Path, tmp_path: Path
) -> None:
    out = tmp_path / "xh.ucsys"
    report = constrain_h_bonds(package, out)
    a, b = (
        json.loads((package / "system.json").read_text()),
        json.loads((out / "system.json").read_text()),
    )
    xa, xb = np.load(package / "positions.npy"), np.load(out / "positions.npy")
    cell = np.array(b["cell_nm"])
    # per molecule type: exactly the bonds with one H, at their r0; the bonds stay
    expected = 0
    for name, mt in a["molecule_types"].items():
        h = {k for k, atom in enumerate(mt["atoms"]) if atom["element"] == "H"}
        want = sorted(
            (tuple(bd["atoms"]), bd["params"]["r0_nm"])
            for bd in mt["bonds"]
            if len(h & set(bd["atoms"])) == 1
        )
        got = sorted(
            (tuple(c["atoms"]), c["length_nm"])
            for c in b["molecule_types"][name].get("constraints", [])
        )
        assert got == want, name
        assert b["molecule_types"][name]["bonds"] == mt["bonds"]
        count = next(c["count"] for c in a["components"] if c["molecule_type"] == name)
        expected += count * len(want)
    assert report.added == expected > 0
    # each constrained distance (minimum image) is its length; only H moved, along its bond
    moved = np.zeros(len(xa), bool)
    for i, j, bond, ai, aj in _global_bonds(b):
        if (ai["element"] == "H") == (aj["element"] == "H"):
            continue
        h, x = (j, i) if aj["element"] == "H" else (i, j)
        d = np.linalg.norm(_min_image(xb[h] - xb[x], cell))
        assert d == pytest.approx(bond["params"]["r0_nm"], rel=1e-12)
        before, after = _min_image(xa[h] - xa[x], cell), _min_image(xb[h] - xb[x], cell)
        assert np.allclose(np.cross(before, after), 0.0, atol=1e-12)  # along the old bond
        moved[h] = True
    assert np.array_equal(xa[~moved], xb[~moved])
    assert report.largest_shift_nm == pytest.approx(np.abs(xb - xa).max(axis=1).max(), rel=1e-6)
    # everything else unchanged; provenance says what was done
    for key in ("forcefield", "components", "cell_nm", "atom_count", "units", "spec_version"):
        assert b[key] == a[key], key
    assert (
        "X-H" in b["provenance"]["notes"]
        and b["provenance"]["created_utc"] == a["provenance"]["created_utc"]
    )


def test_constraining_twice_adds_nothing(package: Path, tmp_path: Path) -> None:
    once = tmp_path / "once.ucsys"
    constrain_h_bonds(package, once)
    report = constrain_h_bonds(once, tmp_path / "twice.ucsys")
    assert report.added == 0
    assert (
        json.loads((once / "system.json").read_text())["molecule_types"]
        == json.loads((tmp_path / "twice.ucsys/system.json").read_text())["molecule_types"]
    )


def _edit(package: Path, tmp_path: Path, change) -> Path:
    bad = tmp_path / "bad.ucsys"
    shutil.copytree(package, bad)
    doc = json.loads((bad / "system.json").read_text())
    change(doc, bad)
    (bad / "system.json").write_text(json.dumps(doc))
    return bad


def test_refusals(package: Path, tmp_path: Path) -> None:
    def velocities(doc, d):
        np.save(d / "velocities.npy", np.zeros((doc["atom_count"], 3)))

    def morse(doc, d):
        mt = doc["molecule_types"]["EC"]
        bond = next(
            b for b in mt["bonds"] if any(mt["atoms"][k]["element"] == "H" for k in b["atoms"])
        )
        bond["form"] = "morse"  # not in spec 0.1, but a later form must be refused, not misread

    def branched_h(doc, d):
        mt = doc["molecule_types"]["EC"]
        h = [k for k, a in enumerate(mt["atoms"]) if a["element"] == "H"]
        heavy = [k for k, a in enumerate(mt["atoms"]) if a["element"] != "H"]
        other = next(k for k in heavy if [h[0], k] not in [b["atoms"] for b in mt["bonds"]]
                     and [k, h[0]] not in [b["atoms"] for b in mt["bonds"]])  # fmt: skip
        mt["bonds"].append(
            {
                "atoms": [other, h[0]],
                "form": "harmonic",
                "params": {"r0_nm": 0.1, "k_kjmol_nm2": 1.0},
            }
        )

    for change, words in (
        (velocities, "velocities"),
        (morse, "harmonic"),
        (branched_h, "two bonds"),
    ):
        sub = tmp_path / change.__name__
        sub.mkdir()
        bad = _edit(package, sub, change)
        with pytest.raises(ConstrainError, match=words):
            constrain_h_bonds(bad, sub / "out.ucsys")
        assert not (sub / "out.ucsys").exists()


def test_existing_output_is_protected_and_the_cli_works(
    package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "xh.ucsys"
    assert main(["constrain", str(package), "-o", str(out)]) == 0
    assert "constraints" in capsys.readouterr().out
    assert main(["constrain", str(package), "-o", str(out)]) == 1  # exists
    assert main(["constrain", str(package), "-o", str(out), "--force"]) == 0
    assert main(["check", str(out)]) == 0
