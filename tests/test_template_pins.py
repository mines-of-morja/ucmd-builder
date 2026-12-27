"""RV-14: `opls-pol` (R0) and `qm-pol` (R1) name the library templates they are built on by hash.

Both take bonded terms, masses and geometries (R1 also the LJ) from `opls-aa-carbonates`. That set
follows the fixed-charge model, and ADR 0014 plans another EC for it. A change there must stop the
two polarizable sources, never change their packages silently. The templates are altered in a copy.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from ucmd_builder.forcefield import library
from ucmd_builder.forcefield.api import SourceError
from ucmd_builder.forcefield.library import load_template
from ucmd_builder.forcefield.opls_pol import OplsPolSource, load_model
from ucmd_builder.forcefield.qm_pol import QmPolSource, load_info
from ucmd_builder.molecule import MoleculeGraph

BASE_SET = "opls-aa-carbonates"
DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "opls-pol": (OplsPolSource(), {}),
    "qm-pol": (QmPolSource(), {"params": "qm_pol_fixture.json"}),
}
R0 = ["EC", "EMC", "DMC", "Li", "PF6"]
R1 = [*R0, "VC", "PC"]
# PC is missing here only because the R1 fixture has no PC data, so the source refuses it anyway.
USED = [("opls-pol", t) for t in R0] + [("qm-pol", t) for t in R1 if t != "PC"]


@pytest.fixture
def library_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The builder reads its library sets from a copy, whose base set directory is returned."""
    root = tmp_path / "forcefields"
    shutil.copytree(library.data_root(), root)

    def forget() -> None:
        library.load_set.cache_clear()
        library.load_template.cache_clear()

    with monkeypatch.context() as m:
        m.setattr(library, "data_root", lambda: root)
        forget()
        yield root / BASE_SET
    forget()


def graph(template: str) -> MoleculeGraph:
    return load_template(BASE_SET, template).graph


def parameterize(source: str, molecule: MoleculeGraph):
    src, options = SOURCES[source]
    return src.parameterize(molecule, options, base_dir=DATA)


def alter(path: Path, pattern: str, new: str) -> None:
    text, n = re.subn(pattern, new, path.read_text(encoding="utf-8"))
    assert n > 0
    path.write_text(text, encoding="utf-8")
    library.load_template.cache_clear()


@pytest.mark.parametrize(("source", "template"), USED)
def test_a_changed_template_stops_the_source(
    library_copy: Path, source: str, template: str
) -> None:
    molecule = graph(template)
    parameterize(source, molecule)  # the unchanged copy is accepted
    alter(library_copy / f"{template}.toml", r"mass = \d+", "mass = 99")
    with pytest.raises(SourceError, match=f"^{source}: .*{template} .*has changed.*source.toml"):
        parameterize(source, molecule)


def test_another_ec_is_named_whichever_molecule_comes_first(library_copy: Path) -> None:
    """R1's Li+ carries the Li+–O(EC) override, whose type it reads from the EC template. An EC
    with other atom names must give the same clear error there."""
    li = graph("Li")
    alter(library_copy / "EC.toml", 'name = "O01"', 'name = "O1"')
    with pytest.raises(SourceError, match=r"^qm-pol: .*EC .*has changed"):
        parameterize("qm-pol", li)


def test_a_change_of_a_template_that_is_not_used_does_not_matter(library_copy: Path) -> None:
    alter(library_copy / "MP.toml", r"mass = \d+", "mass = 99")
    for source, template in USED:
        parameterize(source, graph(template))


def test_every_template_of_the_two_sources_is_pinned_to_the_shipped_file() -> None:
    """A failure here: the library set changed. Which template R0 and R1 use then is the author's
    choice (ADR 0014); do not just copy the new hash into source.toml."""
    r0, r1 = load_model(), load_info()
    assert sorted(r0.species_template.values()) == sorted(R0)
    assert sorted(r1.species_template.values()) == sorted(R1)
    for source in (r0, r1):
        assert source.base_set == BASE_SET
        for species, template in source.species_template.items():
            pinned = source.template_sha256[species]
            assert load_template(BASE_SET, template).sha256 == pinned, template
