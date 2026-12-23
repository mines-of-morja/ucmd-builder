# ucmd-builder

The system builder of **UnitcellMD**. It prepares molecular liquids and electrolytes as
spec-conformant system packages: molecules in, packed and parameterized periodic boxes out. It
never runs MD; that is the job of `ucmd-engine`. Plan and shared spec:
[UnitcellMD](https://github.com/mines-of-morja/UnitcellMD).

**Status:** Gates B1a, the headless builder, and B2a, the GUI preview, are approved
(2026-11-28; [gate records](https://github.com/mines-of-morja/UnitcellMD/tree/main/docs/gates)).
`main` also holds the GUI's results view (B2c, steps 1–3) and its layout and queue page (B2d).
B1b (crystals, Wigner sampling, LAMMPS export) and the rest of the GUI (B2b) follow.

## The GUI

```sh
./start-gui.sh                          # from any directory
./start-gui.sh examples/lp57-1M.toml    # a recipe, a package (*.ucsys) or a finished run
```

The first start creates `.venv` and installs the GUI from PyPI (PySide6, PyVista, VTK, h5py,
Packmol; about 1.5 GB, no sudo). Build a box, look at it in 3D, and run it with the engine
(**Run…**) while temperature and energies plot live; the trajectory plays afterwards. **Open
run…** shows any finished run again, also one started with `ucmd run` on the command line.
The first run asks for the engine program: pick `ucmd-engine/target/release/ucmd`
([docs/engine-for-the-gui.md](docs/engine-for-the-gui.md)).

## Quick start

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'      # includes Packmol (PyPI wheel)
.venv/bin/ucmd-build build examples/lp57-1M.toml -o lp57-1M.ucsys
```

This builds 1 M LiPF₆ in EC:EMC 3:7 (w:w) as in Lehnert 2025: 47 Li⁺, 47 PF₆⁻, 168 EC and
332 EMC (7036 atoms), packed by Packmol in about 20 s. The package is validated with the
spec's reference validator before it is written.

## Recipes

A `build.toml` recipe describes the system: components, where their force-field parameters
come from, composition or counts, box, packing and seed. The same recipe and seed always give
the same package, byte for byte apart from the timestamp. See `examples/` and the design in
`docs/design/B1.md` of the umbrella repo.

```
ucmd-build build RECIPE -o PACKAGE [--force]   recipe → validated system package
ucmd-build compose RECIPE                      composition calculator: counts, box, achieved values
ucmd-build sources                             installed force-field sources (plug-ins)
ucmd-build library [--set NAME]                data sets and templates of the `library` source
ucmd-build xyz PACKAGE -o FILE.xyz             extended XYZ (Å) for OVITO, VMD, Jmol, ase gui
ucmd-build constrain PACKAGE -o OUT            copy with every X-H bond constrained at r0 (a model change)
ucmd-build positions PACKAGE --from SOURCE -o OUT --note WHY [--match names|graph]
                                               copy with the positions and cell of SOURCE
ucmd-build check PACKAGE                       validate a package (ucmd-spec)
```

`positions` makes start states that the recipe cannot: no engine minimizes a package with Drude
particles, so a polarizable package takes the positions of its minimized fixed-charge twin (the
same recipe with another source; `--match names`, atom by atom), or of another model's
equilibrated box (`--match graph`: atoms matched per molecule type by element and bond graph, for
atom orders that differ, such as PF₆⁻ from SMILES and from the library template). The model stays
PACKAGE's; velocities are not copied; the package holds no Drude positions (the run relaxes them).
Every bond must lie within 0.02 nm of its r0 afterwards, and the provenance records the source's
hash, the matching and the note.

## Force-field sources are plug-ins

Parameters come from **sources** that register through the entry-point group
`ucmd_builder.forcefield_sources` (ADR 0008). Built in:

- `library`: curated data sets with a citation for every value. Values are stored as printed
  in the source and converted once.
  - `opls-aa-carbonates`: EC and EMC from LigParGen, Li⁺ from Jensen & Jorgensen 2006, PF₆⁻
    from CL&P (ADR 0009).
  - `water-spcfw`: SPC/Fw water.
  - `argon-rahman1964`: Rahman's argon.
- `opls-pol`: the polarizable OPLS&Pol model as published (Wang & Wu 2026) for EC, EMC, DMC, Li⁺
  and PF₆⁻. It writes Drude sites (spec 0.2.0). Molecules the paper does not cover
  (VC, PC) are refused, and so are species pairs without a printed K_LJ unless the recipe gives
  one with a reason (`unlisted_k_lj`).
- `gromacs-top`: imports GROMACS `.top`/`.itp` files. These are written by LigParGen, ATB,
  ACPYPE (GAFF), OpenFF Interchange and CHARMM-GUI. A recipe must cite the file's source.

A new generator (OpenFF, a graph-network force field, our own fit) is a separate package with
one entry point. `ucmd_builder.forcefield.testkit.check_source` checks it.

## Development

```sh
.venv/bin/pytest                                          # ~25 s; -m "not slow" skips the 7036-atom box
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

- Python ≥ 3.12.
- The tests read the spec fixtures from `../spec` in the workspace layout, or from
  `$UCMD_SPEC_DIR`.

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
