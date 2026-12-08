"""Tests of the two-way cluster bootstrap on stored arrays, rq2lib.bootstrap (KERN-02, KERN-03, KERN-04; D-01, D-05, D-06, D-07).

Small seeded networks are built from raw arrays (load.Net with a nodes frame holding author, families and is_swarm); no CSV and
no real data. Groups of tests: (1) row_data gives the cells of exposure.kernel_cells and honours its options (hit, month, degree
masks, the thin-class cut-off, a degree cap, precomputed strata); (2) the k_trunc rule at the boundary of MIN_PARENTS parents;
(3) the replicate weights: one stream per replicate (a run can be split), Poisson(1) moments, one-way modes, unit weights
reproduce the point fit, two-way spread is at least one-way spread; (4) rows that cannot be fitted and replicates that fail give
NaN and a note, never an exception; (5) Pi(k), kappa(k) and Pi(0) with their limits, the one-way diagnostics, and the
design-effect-adjusted likelihood-ratio test.

Run from the repo root after activating the venv:  python -m pytest tests/test_bootstrap.py
"""
import calendar

import numpy as np
import pandas as pd
import pytest
from scipy import stats

START = calendar.timegm((2026, 1, 1, 0, 0, 0))
END = calendar.timegm((2026, 4, 1, 0, 0, 0))
DAY = 86400


# ---------------------------------------------------------------- helpers
def net_from(node_secs, authors, edges):
    """load.Net from node seconds, one author per node and (parent, child) pairs; ids n00000, n00001, ... in index order."""
    import load
    ids = np.array([f"n{i:05d}" for i in range(len(node_secs))], dtype=object)
    nodes = pd.DataFrame({"id": ids, "author": authors, "families": "Qwen", "is_swarm": False})
    return load.Net(ids, np.array(node_secs, dtype=np.int64), [p for p, _ in edges], [c for _, c in edges], nodes=nodes)


def pa_net(seed, n_children=900, n_authors=15, bulk_share=0.0, n_roots=10, n_heavy=5):
    """Roots dated before the window; children arrive at distinct seconds and attach with probability proportional to k + 1.

    A share bulk_share of the children comes from the author "bulk" and attaches to the first n_heavy roots only.
    """
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.choice(np.arange(START + 10, END - 10), n_children, replace=False))
    node_secs = [START - DAY * (i + 1) for i in range(n_roots)]
    authors = [f"root{i}" for i in range(n_roots)]
    degree = [0] * n_roots
    edges = []
    for t in secs.tolist():
        child = len(node_secs)
        if rng.random() < bulk_share:
            parent, author = int(rng.integers(n_heavy)), "bulk"
        else:
            weight = np.array(degree, dtype=float) + 1
            parent, author = int(rng.choice(len(degree), p=weight / weight.sum())), f"u{int(rng.integers(n_authors))}"
        node_secs.append(t)
        authors.append(author)
        degree[parent] += 1
        degree.append(0)
        edges.append((parent, child))
    return net_from(node_secs, authors, edges)


def context(net, version="v", key="k"):
    """(rep, bounds, months, ctx) of a net on the window START to END."""
    from rq2lib import bootstrap, events, exposure
    rep = events.replay(net, START, END)
    months, bounds = exposure.month_bounds(START, END)
    return rep, bounds, months, bootstrap.net_context(net, rep, bounds, months, version, key)


def top_heavy_net(n_parents, extra_deep):
    """n_parents parents with 5 children each, the first extra_deep of them with a sixth: class k = 5 has exactly n_parents parents."""
    node_secs, authors, edges = [], [], []
    for i in range(n_parents):
        node_secs.append(START - DAY)
        authors.append(f"p{i}")
    t = START + 1000
    for i in range(n_parents):
        for j in range(5 + (1 if i < extra_deep else 0)):
            node_secs.append(t)
            authors.append(f"c{i}_{j}")
            edges.append((i, len(node_secs) - 1))
            t += 60
    return net_from(node_secs, authors, edges)


# ---------------------------------------------------------------- row_data
def test_row_data_cells_equal_kernel_cells():
    """The cells of a row are exactly kernel_cells with the same pool mask: no mask, and a fixed random mask."""
    from rq2lib import bootstrap, exposure
    net = pa_net(1)
    rep, bounds, months, ctx = context(net)
    random_mask = np.random.default_rng(5).random(net.n_nodes) < 0.4
    for mask in (None, random_mask):
        want_cells, want_node_k = exposure.kernel_cells(net, rep, bounds, months, mask)
        rd = bootstrap.row_data(ctx, mask)
        pd.testing.assert_frame_equal(rd["cells"], want_cells)
        pd.testing.assert_frame_equal(rd["node_k"], want_node_k)


def test_options():
    """hit_mask, month_mask, k_min, min_parents, k_max and precomputed strata each change one thing and nothing else."""
    from rq2lib import bootstrap, exposure
    net = pa_net(2)
    rep, bounds, months, ctx = context(net)
    base = bootstrap.row_data(ctx, min_parents=5)
    assert len(ctx["hit_t"]) == len(ctx["hit_edge"]) and (ctx["hit_t"] == net.t[ctx["hit_edge"]]).all()

    hit_mask = np.random.default_rng(3).random(len(ctx["hit_edge"])) < 0.5  # hits only: exposure unchanged
    rd = bootstrap.row_data(ctx, hit_mask=hit_mask, min_parents=5)
    pd.testing.assert_series_equal(rd["cells"]["exposure_s"], base["cells"]["exposure_s"])
    assert int(rd["cells"]["hits"].sum()) == int(hit_mask.sum())
    assert (rd["cells"]["hits"] <= base["cells"]["hits"]).all()

    month_mask = np.array([True, False, True])  # months leave hits and exposure alike
    rd = bootstrap.row_data(ctx, month_mask=month_mask, min_parents=5)
    keep = base["cells"]["month"].isin(months[month_mask])
    pd.testing.assert_frame_equal(rd["cells"], base["cells"][keep].reset_index(drop=True))

    rd = bootstrap.row_data(ctx, k_min=1, min_parents=5)  # no k = 0 cell, so no Pi(0)
    assert (rd["cells"]["k"] >= 1).all() and rd["k_min"] == 1
    assert np.isnan(bootstrap.point_estimate(rd)["pi0"])

    rd = bootstrap.row_data(ctx, min_parents=10)  # the cut-off moves k_trunc by the class table
    table = rd["table"]
    assert rd["min_parents"] == 10
    assert (table["thin"] == (table["n_parents"] < 10)).all()
    assert rd["k_trunc"] == int(table.loc[table["n_parents"] >= 10, "k_hi"].max())

    rd = bootstrap.row_data(ctx, k_max=3, min_parents=5)  # the fit stops at k = 3, k_trunc is still the class-table value
    assert rd["k_trunc"] == base["k_trunc"]
    assert rd["p_fit"]["k"].max() == 3 and rd["cells"].loc[rd["kept"], "k"].max() == 3

    pieces = exposure.kernel_pieces(net, rep, bounds, months)  # precomputed strata: two labels instead of three months
    strata = dict(pieces, months=np.array([7, 8], np.int64), month=pieces["month"] % 2, hit_month=pieces["hit_month"] % 2)
    ctx2 = bootstrap.net_context(net, rep, bounds, months, "v", "k", pieces=strata)
    assert list(ctx2["months"]) == [7, 8]
    rd = bootstrap.row_data(ctx2, month_mask=np.array([True, False]), min_parents=5)
    assert set(rd["cells"]["month"]) == {7}


# ---------------------------------------------------------------- the cut-off
def test_k_trunc_boundary():
    """Edge probe KERN-03 adjacency: a class with exactly 30 parents is not thin; k_trunc is its k_hi; k_trunc + 1 is not fitted."""
    from rq2lib import bootstrap
    rep, bounds, months, ctx = context(top_heavy_net(30, extra_deep=3))
    rd = bootstrap.row_data(ctx)
    table = rd["table"].set_index("k_lo")
    assert table.loc[5, "n_parents"] == 30 and not table.loc[5, "thin"]
    assert table.loc[6, "n_parents"] == 3 and table.loc[6, "thin"]
    assert rd["k_trunc"] == 5 and rd["n_thin_below_k_trunc"] == 0
    assert rd["thin_event_share"] == table.loc[table["thin"], "events"].sum() / table["events"].sum()
    cells = rd["cells"]
    assert 5 in set(cells.loc[rd["kept"], "k"]) and 6 in set(cells["k"]) and 6 not in set(cells.loc[rd["kept"], "k"])
    short = bootstrap.row_data(context(top_heavy_net(29, extra_deep=3))[3])  # 29 parents: classes 1 to 5 are all thin
    assert short["table"].set_index("k_lo").loc[5, "thin"] and short["k_trunc"] == 0 and short["n_thin_below_k_trunc"] == 0


# ---------------------------------------------------------------- weights and streams
def test_stream_per_replicate():
    """Edge probe KERN-03 ordering: replicate r always uses the stream of label r; a run can be split without changing a number."""
    from rq2lib import bootstrap
    net = pa_net(4, n_children=500)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    for mode in bootstrap.MODES:
        loop = [bootstrap.draw_weights(ctx, r, mode) for r in range(6)]
        wp, wu = bootstrap.draw_weights(ctx, 5, mode)
        assert (wp == loop[5][0]).all() and (wu == loop[5][1]).all()
    whole = bootstrap.run(ctx, [rd], 6)[0]
    first = bootstrap.run(ctx, [rd], 3)[0]
    second = bootstrap.run(ctx, [rd], 3, start_rep=3)[0]
    again = bootstrap.run(ctx, [rd], 6)[0]
    for key in ("a", "beta", "converged", "pi"):
        np.testing.assert_array_equal(np.concatenate([first[key], second[key]]), whole[key])
        np.testing.assert_array_equal(again[key], whole[key])


def test_weights_moments():
    """Poisson(1) weights have mean 1 and variance 1; the one-way modes keep the other side at 1."""
    from rq2lib import bootstrap
    ctx = {"version": "v", "net_key": "k", "n_nodes": 200_000, "n_uploaders": 50}
    wp, wu = bootstrap.draw_weights(ctx, 0)
    assert abs(wp.mean() - 1) < 0.01 and abs(wp.var() - 1) < 0.02
    assert wp.dtype == np.float64 and wu.dtype == np.float64 and wp.min() >= 0
    wp_only, wu_ones = bootstrap.draw_weights(ctx, 0, "parent")
    assert (wu_ones == 1).all() and (wp_only == wp).all()
    wp_ones, wu_only = bootstrap.draw_weights(ctx, 0, "uploader")
    assert (wp_ones == 1).all() and (wu_only == wu).all()
    with pytest.raises(ValueError):
        bootstrap.draw_weights(ctx, 0, "three_way")


def test_unit_weights_reproduce_point():
    """With every weight 1 the replicate hits and exposure are the row's cells and the replicate fit is the point fit."""
    from rq2lib import bootstrap
    net = pa_net(6)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    point = bootstrap.point_estimate(rd)
    ones_p, ones_u = np.ones(ctx["n_nodes"]), np.ones(ctx["n_uploaders"])
    hits = np.bincount(rd["hit_cell"], weights=ones_p[rd["hit_parent"]] * ones_u[rd["hit_uploader"]], minlength=len(rd["cells"]))
    np.testing.assert_array_equal(hits, rd["cells"]["hits"].to_numpy())
    np.testing.assert_array_equal(rd["xt"] @ ones_p, rd["cells"]["exposure_s"].to_numpy())
    a, beta, converged, pi = bootstrap._replicate(rd, point, ones_p, ones_u)
    assert abs(a - point["fit"]["a"]) < 1e-12 and abs(beta - point["fit"]["beta"]) < 1e-12
    np.testing.assert_allclose(pi, point["pi"], rtol=1e-9, equal_nan=True)


def test_two_way_at_least_one_way():
    """One uploader makes 30% of the hits to a few heavy parents: both clusters matter, so the two-way spread covers each one-way."""
    from rq2lib import bootstrap
    net = pa_net(7, n_children=700, bulk_share=0.3)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    sd = {mode: np.nanstd(bootstrap.run(ctx, [rd], 100, mode=mode)[0]["beta"], ddof=1) for mode in bootstrap.MODES}
    assert sd["two_way"] >= max(sd["parent"], sd["uploader"]), sd


# ---------------------------------------------------------------- rows that cannot be fitted
def test_empty_and_failed_replicates(monkeypatch):
    """Edge probe KERN-03 empty: no hits, no hit at k = 1 or too few classes give NaN and a note; a replicate without hits is counted."""
    from rq2lib import bootstrap
    net = pa_net(8)
    rep, bounds, months, ctx = context(net)
    children = ctx["edges_per_node"]
    cases = ((children == 0, "no hits"), (children == 1, "no hit in the class of k = 1"),
             ((children >= 1) & (children <= 3), "fewer than 5 non-thin classes"))
    for mask, note in cases:
        rd = bootstrap.row_data(ctx, mask)
        assert rd["fit_note"] == note, (note, rd["fit_note"])
        point = bootstrap.point_estimate(rd)
        assert point["fit"] is None
        boot = bootstrap.run(ctx, [rd], 3)[0]
        assert np.isnan(boot["a"]).all() and np.isnan(boot["beta"]).all()
        row = bootstrap.summarise(rd, point, boot)
        assert np.isnan(row["a"]) and np.isnan(row["beta"]) and row["n_boot"] == 3 and row["n_boot_failed"] == 3
        assert row["n_boot_unconverged"] == 0  # a failed replicate is counted once, as failed
    rd = bootstrap.row_data(ctx, min_parents=5)  # a fitted row whose every replicate has zero weights
    assert rd["fit_note"] == ""
    monkeypatch.setattr(bootstrap, "draw_weights", lambda c, r, mode="two_way": (np.zeros(c["n_nodes"]), np.ones(c["n_uploaders"])))
    boot = bootstrap.run(ctx, [rd], 4)[0]
    assert np.isnan(boot["beta"]).all()
    row = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
    assert row["n_boot"] == 4 and row["n_boot_failed"] == 4 and np.isfinite(row["beta"]) and np.isnan(row["beta_lo"])
    assert row["n_boot_unconverged"] == 0


def test_all_thin_pool_with_hits_is_not_reported_as_no_hits():
    """A pool whose every class is thin has hits: its note names the cause, n_hits is the cut-free count and the share is not 0 (WR-01)."""
    from rq2lib import bootstrap, bins
    net = top_heavy_net(3, 1)  # 3 parents with 5 or 6 children: no class reaches MIN_PARENTS distinct parents
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx)
    assert rd["k_trunc"] is None and rd["thin_event_share"] == 1.0
    assert rd["fit_note"] == f"no non-thin class (every class has fewer than {bins.MIN_PARENTS} parents)"
    assert rd["n_hits_all"] == int(rd["cells"]["hits"].sum()) > 0
    assert rd["n_hits"] == rd["n_hits_all"]  # the hits a fit would have used if it had a cut
    assert rd["n_hits"] / rd["n_edges_pool"] > 0
    assert rd["p_fit"] is None and bootstrap.point_estimate(rd)["fit"] is None
    boot = bootstrap.run(ctx, [rd], 2)[0]
    assert np.isnan(boot["beta"]).all()
    # the same pool with a cap or without truncation is a different row: its note is not the all-thin one
    assert "no non-thin class" not in bootstrap.row_data(ctx, k_max=0)["fit_note"]
    assert "no non-thin class" not in bootstrap.row_data(ctx, truncate=False)["fit_note"]
    # a childless pool keeps "no hits" and a zero count
    empty = bootstrap.row_data(ctx, ctx["edges_per_node"] == 0)
    assert empty["fit_note"] == "no hits" and empty["n_hits"] == 0 and empty["n_hits_all"] == 0


def test_unconverged_replicates_are_counted():
    """summarise counts replicates with a finite beta whose converged flag is False; a failed (NaN) replicate is not counted twice (WR-02)."""
    from rq2lib import bootstrap
    net = pa_net(9, n_children=1200)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    boot = bootstrap.run(ctx, [rd], 6)[0]
    boot["converged"][:] = True
    boot["converged"][1] = boot["converged"][3] = False
    boot["beta"][3] = np.nan  # replicate 3 failed outright, replicate 1 is finite but stopped short
    row = bootstrap.summarise(rd, bootstrap.point_estimate(rd), boot)
    assert row["n_boot_failed"] == 1 + int(np.isnan(boot["beta"][[0, 1, 2, 4, 5]]).sum())
    assert row["n_boot_unconverged"] == 1 + int((~boot["converged"][[0, 2, 4, 5]]).sum())


# ---------------------------------------------------------------- Pi(k), kappa(k), Pi(0), diagnostics
def test_class_summary():
    """Pi(k) with percentile limits per class and kappa(k) = cumulative sum of Pi times class width, limits from replicate kappas."""
    from rq2lib import bootstrap
    net = pa_net(9, n_children=1200)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    boot = bootstrap.run(ctx, [rd], 100)[0]
    table = bootstrap.class_summary(rd, boot)
    assert list(table.columns) == ["class", "k_lo", "k_hi", "k_rep", "events", "exposure_days", "n_parents", "thin", "in_fit",
                                   "pi", "pi_lo", "pi_hi", "kappa", "kappa_lo", "kappa_hi", "kappa_from_k"]
    assert (table["kappa_from_k"] == rd["k_min"]).all()  # where the cumulative mass starts: 0 with a Pi(0), 1 for the whole network (IN-05)
    assert (table["class"].to_numpy() == rd["table"]["class"].to_numpy()).all()
    assert (table["in_fit"] == (table["k_hi"] <= rd["k_trunc"])).all()
    finite = table[["pi", "pi_lo", "pi_hi"]].notna().all(axis=1)
    assert finite.sum() >= 5
    assert (table.loc[finite, "pi_lo"] <= table.loc[finite, "pi"]).all() and (table.loc[finite, "pi"] <= table.loc[finite, "pi_hi"]).all()
    classes, point = rd["classes"], bootstrap.point_estimate(rd)["pi"]
    width = (classes["k_hi"] - classes["k_lo"] + 1).to_numpy(float)
    kappa = np.cumsum(point * width)  # NaN from the first class without a Pi
    np.testing.assert_allclose(table["kappa"].to_numpy(), kappa[table["class"].to_numpy()], equal_nan=True)
    assert (np.diff(table["kappa"].dropna().to_numpy()) >= 0).all()
    replicate_kappa = np.cumsum(boot["pi"] * width, axis=1)
    for c, lo, hi in zip(table["class"], table["kappa_lo"], table["kappa_hi"]):
        values = replicate_kappa[:, c][np.isfinite(replicate_kappa[:, c])]
        np.testing.assert_allclose([lo, hi], np.percentile(values, [2.5, 97.5]))


def test_class_summary_k_min_one_has_a_kappa():
    """With k_min = 1 class 0 has no Pi, but kappa still counts the mass from k = 1 up instead of being NaN throughout (WR-03)."""
    from rq2lib import bootstrap
    net = pa_net(9, n_children=1200)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, k_min=1, min_parents=5)
    boot = bootstrap.run(ctx, [rd], 30)[0]
    table = bootstrap.class_summary(rd, boot)
    assert table.loc[table["k_hi"] < 1, "pi"].isna().all()  # the premise: no exposure at k = 0
    fitted = table[table["pi"].notna()]
    assert len(fitted) >= 5 and fitted["kappa"].notna().all() and fitted["kappa_lo"].notna().all()
    classes = rd["classes"]
    width = (classes["k_hi"] - classes["k_lo"] + 1).to_numpy(float)
    point = bootstrap.point_estimate(rd)["pi"]
    first = fitted["class"].iloc[0]
    assert fitted["kappa"].iloc[0] == pytest.approx(point[first] * width[first])  # mass from k_min up, none from class 0
    assert (np.diff(fitted["kappa"].to_numpy()) >= 0).all()
    assert (table["kappa_from_k"] == 1).all()  # the origin of that kappa is in the table (IN-05)


def test_diag_summary():
    """One-way limits of a and beta (parent only, uploader only) and the mean, sd and skew of the two-way beta."""
    from rq2lib import bootstrap
    net = pa_net(10, n_children=600, bulk_share=0.2)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    parent, uploader, both = (bootstrap.run(ctx, [rd], 30, mode=m)[0] for m in ("parent", "uploader", "two_way"))
    diag = bootstrap.diag_summary(rd, parent, uploader, both)
    for side, boot in (("parent", parent), ("uploader", uploader)):
        for name in ("a", "beta"):
            lo, hi = np.percentile(boot[name][np.isfinite(boot[name])], [2.5, 97.5])
            assert diag[f"{name}_lo_{side}"] == pytest.approx(lo) and diag[f"{name}_hi_{side}"] == pytest.approx(hi)
    beta = both["beta"][np.isfinite(both["beta"])]
    assert diag["beta_mean_two_way"] == pytest.approx(beta.mean())
    assert diag["beta_sd_two_way"] == pytest.approx(beta.std(ddof=1))
    assert diag["beta_skew_two_way"] == pytest.approx(stats.skew(beta, bias=False))


def test_deff_and_adjusted_lr():
    """D-06: deff = replicate variance of beta over the naive profile variance; the LR is divided by it and compared with chi2(1)."""
    from rq2lib import bootstrap, kernel
    net = pa_net(11, n_children=800)
    rep, bounds, months, ctx = context(net)
    rd = bootstrap.row_data(ctx, min_parents=5)
    point = bootstrap.point_estimate(rd)
    boot = bootstrap.run(ctx, [rd], 40)[0]
    row = bootstrap.summarise(rd, point, boot)
    var_boot = np.var(boot["beta"][np.isfinite(boot["beta"])], ddof=1)
    assert row["deff_beta"] == pytest.approx(var_boot / kernel.profile_var_beta(rd["p_fit"], point["fit"]))
    lr, p_value = kernel.lr_beta(rd["p_fit"], point["fit"])
    assert row["lr_naive"] == pytest.approx(lr) and row["p_naive"] == pytest.approx(p_value)
    assert row["lr_adj"] == pytest.approx(lr / row["deff_beta"])
    assert row["p_adj"] == pytest.approx(stats.chi2.sf(row["lr_adj"], 1))
    assert row["beta_sd_boot"] == pytest.approx(np.sqrt(var_boot)) and row["n_boot"] == 40
