"""RQ2 growth-model ladder: the offset a fitted again with beta held fixed, the parameters of M1, M2 and the optional rung M1p_upper (MODEL-01; D-02, D-03).

Run:   python rq2_growth/ladder_fixed_beta.py [--rows m1_m2 m1p_upper] [--max-workers 3] [--provisional]
       Before ladder_run.py: M1 and M2 grow with beta 1 and read the rows m1_m2 of this stage. The rows m1p_upper belong to the optional rung M1' at the upper limit of the
       measured beta, second on the cut list of D-02: with them ladder_run.py and ladder_table.py take that rung by default, and no required result reads them. The rows
       m1_m2 are always written; a request without m1p_upper does not replace a file that holds those rows (exit 2). No argument sets a beta. --provisional marks the rows
       of a test run, which rq2lib.ladder_params then refuses to read.
Input: the frozen network through load.py (HFG_DATA replaces data/); results/rq2/params_{version}.csv for the measured a and beta and the upper 95% limit of beta of the
       pooled four families and of each family, fitness_params_{version}.csv for the measured spreads (HFG_RESULTS replaces results/).
Steps: per version and group the table of the Phase 5 headline fit is built again (refit.inputs, bootstrap.row_data: all parents, truncated at k_trunc) and a is fitted with
       beta held fixed (refit.fit_a_at_beta) at 1, at the upper limit and at the measured beta. The fitness spread is read under (a, 1) as Phase 6 read it under the measured
       kernel (refit.spread_under). Two checks stop the stage: at the measured beta the refit has to give back the measured a on the same hits and the same k_trunc, and
       under the measured kernel the reading has to give back the measured spread (both to IDENTITY_RTOL); the refits would otherwise not read the same data.
Output: results/rq2/ladder_params.csv (rq2lib.ladder_params: one row per version, group and row) and numbers_ladder_fixed_beta.csv (per version and group the
       measured beta, a and spread, what the refit gives for them, a and the spread at beta 1 with the gain in log-likelihood over the measured a at beta 1, the upper
       limit and the a there). 8 significant digits, no date or time of the run: a rerun gives the same bytes whatever --max-workers is. The networks of the matched base
       models are not grown (score_table.BASE_REASON), so no base has a row here.
Runtime: about 20 s at --max-workers 3 (one process per version, about 1 GB each).
Exit codes: 0 done; 1 an input is missing, or a group has no fit or does not give back its measured a or spread; 2 a bad argument or a request that would drop rows.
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
from rq2lib import bootstrap, fitness_params, groups, ladder_params, params, refit  # noqa: E402
from rq2lib.numbers import numbers_frame  # noqa: E402

STAGE = "ladder_fixed_beta"
RQ = "rq2"
IDENTITY_RTOL = 1e-5   # how closely the refits at the measured kernel have to give back the measured a and spread


def refit_version(version):
    """[(rows of ladder_params.csv without `provisional`, rows of the numbers file)] of the pooled four families and each family of a version."""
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
        read = None if group == "pooled" else inp["cohort_family"] == params.FAMILIES.index(group)   # the models a family's spread is read on
        spread = fitness_params.read_fitness_params(version).set_index("group").loc[group]
        sigma_of = lambda phi: float(np.sqrt(np.log1p(phi)))  # noqa: E731
        phi, _ = refit.spread_under(inp, a, beta, read)
        if not np.isclose(sigma_of(phi), spread["lognormal_sigma"], rtol=IDENTITY_RTOL, atol=0.0):
            raise ValueError(f"{version} {group}: under the measured kernel the spread reads {sigma_of(phi):.8g}, but fitness_params_{version}.csv holds "
                             f"{spread['lognormal_sigma']:.8g}: the two do not read the same data")
        one, upper = refit.fit_a_at_beta(rd["p_fit"], 1.0), refit.fit_a_at_beta(rd["p_fit"], limit)
        shared = {"version": version, "group": group, "n_hits": int(rd["n_hits"]), "k_trunc": int(rd["k_trunc"])}
        bound = lambda got: "a is on a bound of the kernel fit" if got["a_at_bound"] else ""  # noqa: E731
        phi_one, why = refit.spread_under(inp, one["a"], 1.0, read)
        rows = [dict(shared, row=ladder_params.ONE_ROW, beta=1.0, a=one["a"], a_at_bound=one["a_at_bound"], beta_source="held at 1, the beta that M1 and M2 grow with",
                     phi=phi_one, sigma=sigma_of(phi_one), note=bound(one), sigma_note=why),
                dict(shared, row=ladder_params.UPPER_ROW, beta=limit, a=upper["a"], a_at_bound=upper["a_at_bound"], beta_source=f"{where}, column beta_hi (upper 95% limit)",
                     phi=float("nan"), sigma=float("nan"), note=bound(upper), sigma_note="")]
        values = {ladder_params.ONE_ROW: {"a_measured": a, "a_at_one": one["a"], "loglik_gain": one["loglik"] - refit.kernel._loglik(rd["p_fit"], a, 1.0),
                                          "sigma_measured": float(spread["lognormal_sigma"]), "sigma_refit_under_measured_kernel": sigma_of(phi), "sigma_at_one": sigma_of(phi_one)},
                  ladder_params.UPPER_ROW: {"beta_measured": beta, "a_measured": a, "a_refit_at_measured_beta": again["a"], "beta_upper": limit, "a_upper": upper["a"],
                                            "n_hits": int(rd["n_hits"])}}
        out.append((rows, [(version, group, row, name, value) for row, named in values.items() for name, value in named.items()]))
    return out


def build_parser():
    """The argument parser: with or without the optional rows, how many processes, and whether the file is a test run; nothing that could set a parameter."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", nargs="+", choices=ladder_params.ROWS, default=list(ladder_params.ROWS), help="rows of the parameter file (default: all; m1_m2 is always written)")
    ap.add_argument("--max-workers", type=int, default=1, help=f"processes, one per version (1 to {len(load.VERSIONS)})")
    ap.add_argument("--provisional", action="store_true", help="mark every row provisional: the ladder refuses to read such a file")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.max_workers <= len(load.VERSIONS):
        ap.error(f"--max-workers must be between 1 and {len(load.VERSIONS)}")
    wanted = set(args.rows) | set(ladder_params.REQUIRED_ROWS)
    if ladder_params.UPPER_ROW not in wanted and ladder_params.has_upper():
        print(f"error: {ladder_params.NAME}.csv holds the rows {ladder_params.UPPER_ROW} of the optional rung, which this request would drop; run without --rows", file=sys.stderr)
        return 2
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
    numbers = numbers_frame([(STAGE, *row) for _, rows in cells for row in rows if row[2] in wanted] + [(STAGE, "", "", "", "provisional", args.provisional)])
    print(f"wrote {ladder_params.write_ladder_params([dict(row, provisional=args.provisional) for rows, _ in cells for row in rows if row["row"] in wanted])}")
    print(f"wrote {load.save_table(numbers, 'numbers_ladder_fixed_beta', RQ, float_format=params.FLOAT_FORMAT)}")
    for _, rows in cells:
        value = {name: v for *_, name, v in rows}
        print(f"result: {rows[0][0]} {rows[0][1]}: beta {value['beta_measured']:.4g} with a {value['a_measured']:.4g} and sigma {value['sigma_measured']:.4g}; at beta 1 a "
              f"{value['a_at_one']:.4g} and sigma {value['sigma_at_one']:.4g}; at the upper limit {value['beta_upper']:.4g} a {value['a_upper']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
