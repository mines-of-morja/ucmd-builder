"""Write tests/data/qm_pol_fixture.json, the stated test fixture of the source `qm-pol`.

    .venv/bin/python tests/data/make_qm_pol_fixture.py

A parameter file in the format of UnitcellMD tools/qm/pol_r1_params.py ("ucmd-qm-pol-params" 1)
for all six species of the target electrolyte, made before any R1 QM result exists. **It is not
R1 and no package for a study may use it.** Its numbers:

- EC, DMC, EMC, Li, PF6: OPLS&Pol's printed q' and atomic α (SI Tables 7-9, the opls-pol data
  file), per template atom through opls_pol.label_atoms; A is set to Σ α (the printed A differs
  from Σ α by up to 0.02 Å³, SI rounding); μ as printed.
- VC: our smoke-level QM (tools/qm, `qm_pol_vc_smoke.json`: B3LYP5-D3(BJ)/def2-SVP geometry,
  RESP on a B3LYP5/def2-SVP ESP, M06-2X/def2-SVPD finite-field α and μ split by MBIS volumes).
- K_LJ: SI Table 10 where printed; 1 for Li+ pairs and for PF6-PF6 (as R0); every other pair by
  SI Eq. 14 from the fixture's A and μ. Eq. 14 needs r_CoM for VC-PF6, which no source gives:
  the fixture uses EC-PF6's printed r_CoM, a stand-in that only keeps the table complete.
- One Li+-O(carbonyl) override for EC with Dang's Li+ σ, ε against the template's carbonyl O by
  the geometric rule, so that the override path is exercised with numbers that come from sources.
"""

from __future__ import annotations

import json
import math
from itertools import combinations_with_replacement
from pathlib import Path

from ucmd_builder.forcefield.library import load_template
from ucmd_builder.forcefield.opls_pol import data_dir, label_atoms

HERE = Path(__file__).resolve().parent
R0_NAME = {"EC": "EC", "DMC": "DMC", "EMC": "EMC", "Li": "Li+", "PF6": "PF6-"}
C0, C1 = 0.25, 0.11  # SI Eq. 14


def eq14(r, ak, as_, qk, qs, mk, ms):
    den = ak * as_
    return 1.0 / (
        1 + C0 * r * r * (qk**2 * as_ + qs**2 * ak) / den + C1 * (mk**2 * as_ + ms**2 * ak) / den
    )


def r0_species(sp: str, params: dict) -> dict:
    name = R0_NAME[sp]
    table = {**params["molecules"], **params["ions"]}[name]
    t = load_template("opls-aa-carbonates", sp)
    labels = label_atoms(name, t.graph.elements, t.graph.bonds)
    q = {a["label"]: a["q"] for a in table["atoms"]}
    al = {a["label"]: (table["A"] if a["alpha"] is None else a["alpha"]) for a in table["atoms"]}
    atoms = [
        {"name": a.name, "element": e, "q_e": q[lab], "alpha_A3": al[lab]}
        for a, e, lab in zip(t.parameters.atoms, t.graph.elements, labels, strict=True)
    ]
    nb = {i: [] for i in range(len(atoms))}
    for i, j in t.graph.bonds:
        nb[i].append(j)
        nb[j].append(i)
    for i, a in enumerate(atoms):
        a["alpha_lumped_A3"] = (
            0.0
            if a["element"] == "H"
            else a["alpha_A3"]
            + sum(atoms[j]["alpha_A3"] for j in nb[i] if atoms[j]["element"] == "H")
        )
    return {
        "charge": table["Q"],
        "atoms": atoms,
        "A_A3": round(sum(a["alpha_A3"] for a in atoms), 6),
        "A_sd_A3": table["A_sd"],
        "mu_D": table["mu_debye"],
        "mu_sd_D": table["mu_sd"],
        "descriptors": "FIXTURE: OPLS&Pol SI Tables 7-9 (R0 numbers), A = sum of alpha",
        "class": "fixture",
    }


def main() -> None:
    params = json.loads((data_dir() / "parameters.json").read_text())
    species = {sp: r0_species(sp, params) for sp in R0_NAME}
    vc = json.loads((HERE / "qm_pol_vc_smoke.json").read_text())["species"]["VC"]
    vc["descriptors"] = "FIXTURE: smoke-level QM, " + vc["descriptors"]
    species["VC"] = vc
    printed = {tuple(sorted((p["species_1"], p["species_2"]))): p for p in params["pairs"]}
    back = {v: k for k, v in R0_NAME.items()}
    printed = {tuple(sorted(back[s] for s in k)): v for k, v in printed.items()}
    k_lj = []
    for a, b in combinations_with_replacement(sorted(species), 2):
        key = (a, b)
        if "Li" in key or key == ("PF6", "PF6"):
            k_lj.append({"species": list(key), "K": 1.0, "class": "fixture", "origin": "as R0"})
            continue
        if key in printed and "K_LJ" in printed[key]:
            k_lj.append(
                {
                    "species": list(key),
                    "K": printed[key]["K_LJ"],
                    "class": "fixture",
                    "origin": "OPLS&Pol SI Table 10",
                }
            )
            continue
        sa, sb = species[a], species[b]
        r = 0.0
        if sa["charge"] or sb["charge"]:
            r = printed[("EC", "PF6")]["r_com_A"]  # stand-in, see the docstring
        k = eq14(r, sa["A_A3"], sb["A_A3"], sa["charge"], sb["charge"], sa["mu_D"], sb["mu_D"])
        k_lj.append(
            {
                "species": list(key),
                "K": round(k, 6),
                "class": "fixture",
                "origin": "SI Eq. 14 from the fixture's A and mu"
                + (" (r_CoM stand-in)" if r else ""),
            }
        )
    lj = json.loads((data_dir() / "lj.json").read_text())
    li = lj["types"][lj["sites"]["Li+"]["Li"]]
    ec_o = next(
        a for a in load_template("opls-aa-carbonates", "EC").parameters.atoms if a.name == "O01"
    )
    o_lj = load_template("opls-aa-carbonates", "EC").parameters.lj[ec_o.type]
    sigma = math.sqrt(li["sigma_A"] * o_lj.sigma_nm * 10.0)
    eps = math.sqrt(li["epsilon_kcalmol"] * o_lj.epsilon_kjmol / 4.184)
    doc = {
        "format": "ucmd-qm-pol-params",
        "version": 1,
        "stage": "FIXTURE (not R1)",
        "design": "UnitcellMD docs/design/POL-R1-qm-inputs.md",
        "smoke": True,
        "generated": {"by": "tests/data/make_qm_pol_fixture.py"},
        "choices": {"note": "test fixture"},
        "units": {"q": "e", "alpha": "angstrom^3", "mu": "debye"},
        "species": species,
        "k_lj": k_lj,
        "missing_k_lj": [],
        "li_pair_overrides": [
            {
                "species": ["Li", "EC"],
                "atoms": ["Li", "O01"],
                "units": {"length": "angstrom", "energy": "kcal/mol"},
                "sigma": round(sigma, 6),
                "epsilon": round(eps, 6),
                "origin": "FIXTURE: Dang Li+ with EC O01 by the geometric rule",
            }
        ],
    }
    (HERE / "qm_pol_fixture.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print("wrote", HERE / "qm_pol_fixture.json")


if __name__ == "__main__":
    main()
