"""RQ2 growth-model ladder, optional: the offset a fitted again at the upper limit of the measured beta, the parameters of the rung M1p_upper (MODEL-01; D-02, D-03).

Run:   python rq2_growth/ladder_fixed_beta.py [--rows m1p_upper] [--max-workers 3] [--provisional]
       Second on the cut list of D-02: no required result reads this stage. No argument sets a beta. --provisional marks the rows of a test run, which
       rq2lib.ladder_params then refuses to read. Afterwards the rung is grown and scored by naming it beside the seven others:
           python rq2_growth/ladder_run.py --rungs M0 M1 M1p M2 M3 joint gamma M1p_upper --max-workers 20
           python rq2_growth/ladder_table.py --rungs M0 M1 M1p M2 M3 joint gamma M1p_upper
Input: the frozen network through load.py (HFG_DATA replaces data/); results/rq2/params_{version}.csv for the measured a and beta and the upper 95% limit of beta of the
       pooled four families and of each family (HFG_RESULTS replaces results/).
Steps: per version and group the table of the Phase 5 headline fit is built again (refit.inputs, bootstrap.row_data: all parents, truncated at k_trunc) and a is fitted with
       beta held fixed (refit.fit_a_at_beta), once at the upper limit and once at the measured beta. The second fit has to give back the measured a (to IDENTITY_RTOL) on
       the same hits and the same k_trunc, or the stage stops: the first one would then not belong to the kernel whose limit it uses.
Output: results/rq2/ladder_params.csv (rq2lib.ladder_params: a at the upper limit, one row per version and group) and numbers_ladder_fixed_beta.csv (per version and group the
       measured beta and a, the a that the refit gives at the measured beta, the upper limit and the a there). 8 significant digits, no date or time of the run: a rerun
       gives the same bytes whatever --max-workers is. The networks of the matched base models are not grown (score_table.BASE_REASON), so no base has a row here.
Runtime: about 1 min at --max-workers 3 (one process per version, about 1 GB each).
Exit codes: 0 done; 1 an input is missing, or a group has no fit or does not give back its measured a; 2 a bad argument.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402

import load  # noqa: E402
from rq2lib import bootstrap, groups, ladder_params, params, refit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_fixed_beta"
RQ = "rq2"
IDENTITY_RTOL = 1e-5   # how closely a at the measured beta has to give back the measured a


def refit_version(version):
    """[(row of ladder_params.csv without `provisional`, rows of the numbers file)] of the pooled four families and each family of a version."""
    inp = refit.inputs(version)
    out = []
    for group in ladder_params.GROUPS:
        kernel, where = ladder_params.kernel_row(version, group)
        a, beta, limit = (float(kernel[name]) for name in ("a", "beta", "beta_hi"))
        rd = bootstrap.row_data(inp["ctx"], node_mask=None if group == "pooled" else groups.family_mask(inp["net"], group), truncate=True, k_min=0)
        if rd["fit_note"]:
            raise ValueError(f"{version} {group}: no fit: {rd['fit_note']}")
        again = refit.fit_a_at_beta(rd["p_fit"], beta)
        if not np.isclose(again["a"], a, rtol=IDENTITY_RTOL, atol=0.0) or (rd["n_hits"], rd["k_trunc"]) != (kernel["n_hits"], kernel["k_trunc"]):
            raise ValueError(f"{version} {group}: at the measured beta the refit gives a = {again['a']:.8g} on {rd['n_hits']} hits up to k = {rd['k_trunc']}, but {where} holds "
                             f"a = {a:.8g} on {kernel['n_hits']} hits up to k = {kernel['k_trunc']}: the two fits do not read the same data")
        upper = refit.fit_a_at_beta(rd["p_fit"], limit)
        row = {"version": version, "group": group, "row": ladder_params.UPPER_ROW, "beta": limit, "a": upper["a"], "a_at_bound": upper["a_at_bound"],
               "beta_source": f"{where}, column beta_hi (upper 95% limit)", "n_hits": int(rd["n_hits"]), "k_trunc": int(rd["k_trunc"]),
               "note": "a is on a bound of the kernel fit" if upper["a_at_bound"] else ""}
        values = {"beta_measured": beta, "a_measured": a, "a_refit_at_measured_beta": again["a"], "beta_upper": limit, "a_upper": upper["a"], "n_hits": int(rd["n_hits"])}
        out.append((row, [(version, group, ladder_params.UPPER_ROW, name, value) for name, value in values.items()]))
    return out


def build_parser():
    """The argument parser: which rows, how many processes, and whether the file is a test run; nothing that could set a parameter."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", nargs="+", choices=ladder_params.ROWS, default=list(ladder_params.ROWS), help="rows of the parameter file (there is one)")
    ap.add_argument("--max-workers", type=int, default=1, help=f"processes, one per version (1 to {len(load.VERSIONS)})")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional: the ladder refuses to read such a file")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.max_workers <= len(load.VERSIONS):
        ap.error(f"--max-workers must be between 1 and {len(load.VERSIONS)}")
    try:
        if args.max_workers == 1:
            done = [refit_version(version) for version in load.VERSIONS]
        else:
            with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
                done = list(pool.map(refit_version, load.VERSIONS))
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    cells = [cell for version in done for cell in version]
    numbers = numbers_frame([(STAGE, *row) for _, rows in cells for row in rows] + [(STAGE, "", "", "", "provisional", args.provisional)])
    print(f"wrote {ladder_params.write_ladder_params([dict(row, provisional=args.provisional) for row, _ in cells])}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_fixed_beta', RQ, float_format=params.FLOAT_FORMAT)}")
    for _, rows in cells:
        value = {name: v for *_, name, v in rows}
        print(f"result: {rows[0][0]} {rows[0][1]}: beta {value['beta_measured']:.4g} with a {value['a_measured']:.4g}, at the upper limit {value['beta_upper']:.4g} a {value['a_upper']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
