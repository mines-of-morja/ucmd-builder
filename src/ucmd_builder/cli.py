"""`ucmd-build`: the builder's command-line interface (design/B1.md §11)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from . import __version__
from .build import BuildError, build, created_by
from .composition import compose
from .constrain import ConstrainError
from .forcefield import registry
from .forcefield.api import SourceError
from .forcefield.library import list_sets, load_set, load_template
from .molecule import MoleculeError
from .packing import PackingError
from .positions import MAX_BOND_DEVIATION_NM, PositionsError
from .recipe import RecipeError, load_recipe


def _cmd_build(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.recipe)
    built = build(recipe, progress=None if args.quiet else lambda m: print(m, file=sys.stderr))
    from .package import write_package

    out = write_package(built, args.output, overwrite=args.force)
    packing = built.provenance["packing"]
    dmin = packing.get("min_intermolecular_distance_nm")
    print(
        f"wrote {out}: {built.atom_count} atoms, "
        f"{', '.join(f'{n} {m.name}' for m, n in zip(built.molecules, built.counts, strict=True))}"
        ", "
        f"box {built.box_nm:.4f} nm, {packing['program']}"
        + (f", closest intermolecular pair {dmin:.3f} nm" if dmin else "")
    )
    if "notes" in built.provenance:
        print(f"note: {built.provenance['notes']}", file=sys.stderr)
    return 0


def _cmd_compose(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.recipe)
    if recipe.composition is None:
        raise RecipeError("the recipe has no [composition]")
    from .build import component_masses

    result = compose(recipe.composition, component_masses(recipe))
    print(json.dumps(result.to_json(), indent=2))
    return 0


def _cmd_sources(args: argparse.Namespace) -> int:
    for name, info in registry.available().items():
        source = registry.get(name)
        print(f"{name:<14} version {source.version:<4} {info.target}  ({info.distribution})")
    return 0


def _cmd_library(args: argparse.Namespace) -> int:
    for set_name in [args.set] if args.set else list_sets():
        ds = load_set(set_name)
        c = ds.conventions
        print(
            f"{ds.name} (v{ds.version}, {ds.family}: {c.combination_rule}, "
            f"1-4 {c.scale_14_lj}/{c.scale_14_coulomb})"
        )
        for name in ds.template_names():
            t = load_template(set_name, name)
            print(
                f"  {name:<8} {t.graph.formula():<10} z = {t.graph.formal_charge:+d}  "
                f"{t.description}"
            )
    return 0


def _cmd_xyz(args: argparse.Namespace) -> int:
    from .xyz import write_xyz

    n = write_xyz(args.package, args.output)
    print(f"wrote {args.output}: {n} atoms (extended XYZ, Å)")
    return 0


def _cmd_constrain(args: argparse.Namespace) -> int:
    from .constrain import constrain_h_bonds

    r = constrain_h_bonds(args.package, args.output, overwrite=args.force)
    types = ", ".join(f"{k} {v}" for k, v in r.per_type.items() if v)
    print(
        f"wrote {args.output}: {r.added} X-H constraints ({types or 'none new'}); "
        f"largest hydrogen move {r.largest_shift_nm:.4g} nm. This is a model change."
    )
    return 0


def _cmd_positions(args: argparse.Namespace) -> int:
    from .positions import positions_from

    r = positions_from(
        args.package,
        args.source,
        args.output,
        note=args.note,
        match=args.match,
        max_bond_deviation_nm=args.max_bond_deviation_nm,
        overwrite=args.force,
    )
    reordered = f"; atoms reordered in {', '.join(r.remapped)}" if r.remapped else ""
    print(
        f"wrote {args.output}: the model of {args.package} with the positions and cell of "
        f"{args.source}{reordered}; largest bond deviation from r0 "
        f"{r.largest_bond_deviation_nm:.4f} nm. Velocities: none (the run generates them)."
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from ucmd_spec.system import validate_system_package

    report = validate_system_package(args.package)
    for issue in report.issues:
        print(f"{issue.code}  {issue.message}  ({issue.location})")
    print("OK" if report.ok else "INVALID", args.package)
    return 0 if report.ok else 1


def _cmd_gui(args: argparse.Namespace) -> int:
    missing = [
        m
        for m in ("PySide6", "pyvista", "pyvistaqt", "h5py")
        if importlib.util.find_spec(m) is None
    ]
    if missing:
        print(
            f"the GUI needs {', '.join(missing)}: pip install -e '.[gui]' (or 'ucmd-builder[gui]')",
            file=sys.stderr,
        )
        return 2
    from .gui import main as gui_main

    return gui_main([str(p) for p in args.paths])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ucmd-build", description="UnitcellMD system builder")
    ap.add_argument("--version", action="version", version=created_by())
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="recipe → validated system package")
    p.add_argument("recipe", type=Path)
    p.add_argument(
        "-o", "--output", type=Path, required=True, help="package directory, e.g. box.ucsys"
    )
    p.add_argument("--force", action="store_true", help="replace an existing package")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=_cmd_build)
    p = sub.add_parser(
        "compose", help="composition calculator: counts, box, achieved concentrations"
    )
    p.add_argument("recipe", type=Path)
    p.set_defaults(func=_cmd_compose)
    p = sub.add_parser("sources", help="installed force-field sources")
    p.set_defaults(func=_cmd_sources)
    p = sub.add_parser("library", help="data sets and templates of the library source")
    p.add_argument("--set")
    p.set_defaults(func=_cmd_library)
    p = sub.add_parser("xyz", help="write a package as extended XYZ (Å) for viewers")
    p.add_argument("package", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.set_defaults(func=_cmd_xyz)
    p = sub.add_parser(
        "constrain", help="copy a package with every X-H bond constrained at r0 (a model change)"
    )
    p.add_argument("package", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--force", action="store_true", help="replace an existing package")
    p.set_defaults(func=_cmd_constrain)
    p = sub.add_parser(
        "positions",
        help="copy a package with the positions and cell of another package of the same "
        "molecules (e.g. its minimized fixed-charge twin)",
    )
    p.add_argument("package", type=Path, help="the package whose model is kept")
    p.add_argument(
        "--from", dest="source", type=Path, required=True, help="the package of the positions"
    )
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--note", required=True, help="why, recorded in provenance.notes")
    p.add_argument(
        "--match",
        choices=("names", "graph"),
        default="names",
        help="names (default): atom by atom the same name, element and mass; graph: per "
        "molecule type by element and bond graph, for atom orders that differ (PF6-)",
    )
    p.add_argument(
        "--max-bond-deviation-nm",
        type=float,
        default=MAX_BOND_DEVIATION_NM,
        help="refuse if a bond lies farther from its r0 after the copy (default %(default)s)",
    )
    p.add_argument("--force", action="store_true", help="replace an existing package")
    p.set_defaults(func=_cmd_positions)
    p = sub.add_parser("check", help="validate a system package (ucmd-spec)")
    p.add_argument("package", type=Path)
    p.set_defaults(func=_cmd_check)
    p = sub.add_parser("gui", help="the GUI preview: build, view and run systems")
    p.add_argument(
        "paths",
        type=Path,
        nargs="*",
        help="a recipe, a package (*.ucsys), a run (its folder or run.toml), molecule files "
        "(*.xyz) or result tables (*.tsv) to open",
    )
    p.set_defaults(func=_cmd_gui)
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        RecipeError,
        SourceError,
        BuildError,
        PackingError,
        MoleculeError,
        ConstrainError,
        PositionsError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["__version__", "main"]
