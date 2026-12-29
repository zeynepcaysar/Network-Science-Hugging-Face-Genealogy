"""The fitness of the models that exist at the cutoff (rq2lib/history.py; MODEL-04, D-12, CR-01 and WR-01 of the Phase 8 review).

The reading is checked against numbers made another way: the quadrature against scipy, the month factors and a against the kernel fit of Phase 5 when every model has the
same fitness, the whole against its own likelihood, and a planted network whose fitness is known against the reading and against its own forecast.

Run from the repo root after activating the venv:  python -m pytest tests/test_history.py -m "not data and not slow"
"""
import functools
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

import load
import test_refit
from test_refit import CUT, END, FAMILIES, START, VERSION

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "rq2_growth"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

A, SIGMA = 0.3, 0.6   # the planted rule: a spread that is wide enough to show, on 40,000 models


# ---------------------------------------------------------------- one model
@pytest.mark.parametrize("n, mu, v", [(0, 0.02, 0.2), (0, 4.0, 0.2), (1, 0.3, 0.05), (7, 2.0, 0.4), (4000, 2500.0, 0.2), (3, 60.0, 1.0)])
def test_posterior_against_scipy(n, mu, v):
    """The mean of the fitness, of its squared log and the likelihood of one model are those of a direct integration over the lognormal of mean 1."""
    from rq2lib import history
    mode = np.log((n + 1 / np.expm1(v)) / (mu + 1 / np.expm1(v)))
    log_f = lambda y: n * y - mu * np.exp(y) - (y + v / 2) ** 2 / (2 * v)  # noqa: E731
    base = log_f(mode)
    total, first, second = (integrate.quad(lambda y: g(y) * np.exp(log_f(y) - base), mode - 6, mode + 6, points=[mode - 0.1, mode, mode + 0.1], limit=500, epsabs=0)[0]
                            for g in (lambda y: 1.0, np.exp, lambda y: y * y))
    mean, square, log_lik = (x[0] for x in history.posterior([n], [mu], v))
    assert mean == pytest.approx(first / total, rel=1e-5) and square == pytest.approx(second / total, rel=1e-4, abs=1e-7)
    assert log_lik == pytest.approx(np.log(total) + base - 0.5 * np.log(2 * np.pi * v), abs=1e-5)


def test_posterior_without_data_is_the_prior():
    from rq2lib import history
    mean, second, log_lik = history.posterior([0.0], [0.0], 0.3)
    assert mean[0] == pytest.approx(1.0, abs=1e-9) and log_lik[0] == pytest.approx(0.0, abs=1e-9) and second[0] == pytest.approx(0.3 + 0.15 ** 2, rel=1e-9)


# ---------------------------------------------------------------- the planted network
def schedule():
    """600 roots and 40,000 models with one parent each, ever more of them a month, from January 2023 to October 2026."""
    rng = np.random.default_rng(812)
    when = lambda n, power: np.sort(START + 3600 + ((END - START - 7200) * rng.random(n) ** power).astype(np.int64))  # noqa: E731
    roots, slots = when(600, 0.8), when(40_000, 0.6)
    roots[:20] = START + np.arange(20)
    return load.Schedule(roots, slots, root_ids=np.array([f"r{i:04d}" for i in range(600)], object))


@functools.lru_cache(maxsize=None)
def planted(rung):
    """(network, true fitness of its models, inputs of the refits) grown by M1 or M2 with A and SIGMA."""
    from rq2lib import refit
    kwargs = {} if rung == "M1" else {"eta": ("lognormal", SIGMA)}
    net = load.simulate(schedule(), rung, a=A, seed=("test_history", rung, 1), **kwargs)
    true = None if rung == "M1" else net.nodes["eta"].to_numpy(np.float64) * np.exp(-SIGMA ** 2 / 2)
    return net, true, refit.net_inputs(net, VERSION, START, END, net.node_sec)


@functools.lru_cache(maxsize=None)
def refitted(rung):
    from rq2lib import refit
    return refit.pre_cutoff(planted(rung)[2], "pooled")


def pre(inp):
    from rq2lib import holdout, refit
    return holdout.cutoff_masks(inp["ctx"], refit.FORECAST_CUTOFF)[0]


def test_without_fitness_it_is_the_kernel_fit(monkeypatch):
    """With every model at fitness 1 the month factors and a are those of the Phase 5 likelihood at beta 1 on all degrees."""
    from rq2lib import bootstrap, history, refit
    inp = planted("M1")[2]
    t = history.tables(inp["ctx"], pre(inp))
    ones = np.ones(len(t["node"]))
    monkeypatch.setattr(history, "posterior", lambda n, mu, v: (ones, np.full(len(ones), v), np.zeros(len(ones))))
    got = history.fit(t, 1.0)
    want = refit.fit_a_at_beta(bootstrap.row_data(inp["ctx"], truncate=False, month_mask=pre(inp), k_min=0)["p_fit"], 1.0)
    assert got["a"] == pytest.approx(want["a"], rel=1e-4)   # Phase 5 reads the hits by degree class, this module by degree
    month = np.asarray(inp["ctx"]["hit_month"])
    assert np.array_equal(np.bincount(month[pre(inp)[month]], minlength=len(got["c"])), t["h_month"])
    per_month = (t["ks"] @ np.eye(t["n_months"]) + got["a"] * (t["s"] @ np.eye(t["n_months"]))).sum(axis=0)
    assert np.allclose(got["c"] * per_month, t["h_month"], rtol=1e-9)


def test_the_numbers_maximise_the_likelihood():
    """No step away in a, sigma or a month factor raises the likelihood, and a refit without fitness reads a smaller a, as the module says."""
    from rq2lib import history
    _, _, inp = planted("M2")
    t = history.tables(inp["ctx"], pre(inp))
    got = history.fit(t, 1.0)
    assert got["note"] == "" and got["steps"] < history.MAX_EVALS
    rule = history._Fit(t, got["a"], (1.0,), True, False, 0)
    m = int(rule.used.sum())
    best = np.concatenate([np.log(got["c"][rule.used]), [2 * np.log(got["sigma"])], [np.log(got["a"])]])
    top = rule.step(best)[1]
    assert top == pytest.approx(got["loglik"], abs=1e-3)
    for i in (0, m // 2, m - 1, m, m + 1):
        for move in (-0.05, 0.05):
            other = best.copy()
            other[i] += move
            assert rule.step(other)[1] < top, i
    assert got["a"] > refitted("M2")["kernel1"]["a"]


def test_the_planted_rule_comes_back():
    """a, sigma and the fitness of the old models are close to the planted ones; the summed weight of the old models is right to a few percent (WR-01)."""
    from rq2lib import history
    net, true, inp = planted("M2")
    got = history.read(inp, refitted("M2"), "M2", "pooled")
    assert got["note"] == "" and got["a"] == pytest.approx(A, rel=0.1) and got["sigma"] == pytest.approx(SIGMA, rel=0.12)
    old = net.node_sec < CUT
    degree = np.bincount(net.parent[net.t < CUT], minlength=net.n_nodes)
    weight = lambda eta, a: float((eta * (degree + a))[old].sum())  # noqa: E731
    assert weight(got["eta"], got["a"]) == pytest.approx(weight(true, A), rel=0.05)
    top = np.argsort(degree)[-10:]
    assert np.allclose(got["eta"][top], true[top], rtol=0.2)
    assert (got["eta"][~old] == 1.0).all() and got["eta"][old].mean() == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("rung", ["M2", "M1"])
def test_a_planted_rule_survives_its_own_forecast(rung):
    """A network grown by the rung, cut at the cutoff, refitted and forecast by the code of the forecast: its own leaf share and top-10 share after the cutoff lie among the
    forecasts (WR-01). The fitness reading that the forecast had before the correction fails this."""
    import forecast
    from rq2lib import forward_sim, history, refit
    net, _, inp = planted(rung)
    got = refitted(rung)
    start = forward_sim.start_state(net, CUT, END)
    spec, old = refit.settings_from(got, rung, "a planted network"), None
    if rung == "M2":
        mine = history.read(inp, got, rung, "pooled")
        old = mine["eta"][net.index_of(start["schedule"].root_ids[:start["counts"]["history_models"]])]
        spec.update(a=mine["a"], sigma=mine["sigma"], eta=("lognormal", mine["sigma"]))
    real = forecast.forecast_statistics(forecast.real_counterpart(net, start), CUT)
    grown = [forecast.forecast_statistics(forecast.grow_on(start, spec, old, ("test_history", "forecast", rung, i), load.SIM_STEP), CUT) for i in range(20)]
    for name in ("leaf_share", "top10_share"):
        values = np.array([float(g[name]) for g in grown])
        slack = 3 * values.std()   # the point values of a refit are not the planted ones
        assert values.min() - slack <= float(real[name]) <= values.max() + slack, (name, float(real[name]), values.min(), values.max())
        assert np.median(values) == pytest.approx(float(real[name]), rel=0.1 if name == "top10_share" else 0.01), name


# ---------------------------------------------------------------- the revision: distinct parents, and M3 with its own a and curve (history_slots)
def brute_clock(share):
    """(length of a slot, what is left of it after each parent's own draw) over every order in which the parents can have been drawn."""
    total, length, after = 0.0, 0.0, np.zeros(len(share))
    for order in itertools.permutations(range(len(share))):
        chance, used, time, ends = 1.0, 0.0, 0.0, []
        for j in order:
            chance *= share[j] / (1 - used)
            time += 1 / (1 - used)
            ends.append(time)
            used += share[j]
        total, length = total + chance, length + chance * time
        after[list(order)] += chance * (time - np.array(ends))
    return length / total, after / total


def test_the_clock_of_a_slot():
    """Against every order of the parents: exact for two parents of which one is small, close for more, and without a hub simply the number of draws."""
    from rq2lib import history_slots
    shares = [(0.7, 1e-5), (0.8, 1e-5, 1e-5, 1e-5), (0.02, 0.01, 0.005), (1e-6,) * 5]
    length, after = history_slots.slot_clock(np.concatenate(shares), np.array([2, 4, 3, 5]), np.array([0, 2, 6, 9]))
    at = 0
    for i, share in enumerate(shares):
        want, left = brute_clock(share)
        assert length[i] == pytest.approx(want, rel=0.02) and after[at:at + len(share)] == pytest.approx(left, rel=0.03), share
        at += len(share)
    assert length[3] == pytest.approx(5.0, abs=1e-4) and after[-1] == pytest.approx(2.0, abs=1e-4)   # five alike: two of the five draws come after a parent's own, on average


def test_without_shared_children_it_is_the_first_reading():
    from rq2lib import history, history_slots
    _, _, inp = planted("M2")   # one parent each
    one, two = history.read(inp, refitted("M2"), "M2", "pooled"), history_slots.read(inp, refitted("M2"), "M2", "pooled")
    assert two["note"] == "" and two["a"] == pytest.approx(one["a"], rel=1e-4) and two["sigma"] == pytest.approx(one["sigma"], rel=1e-4)
    assert np.allclose(one["eta"], two["eta"], rtol=1e-4)


HUB_ETA = 4.0


@functools.lru_cache(maxsize=None)
def hub_network():
    """A network in which one early, fit model takes most of the links and one model in five has two to four parents; (network, true fitness, inputs)."""
    from rq2lib import refit
    base = schedule()
    rng = np.random.default_rng(813)
    m = np.where(rng.random(len(base.slot_sec)) < 0.2, rng.integers(2, 5, len(base.slot_sec)), 1)
    m[:50] = 1
    many = load.Schedule(base.root_sec, base.slot_sec, m, root_ids=base.root_ids)
    eta = np.exp(0.25 * rng.standard_normal(many.n_nodes) - 0.25 ** 2 / 2)
    eta[0] = HUB_ETA
    net = load.simulate(many, "M2", a=A, eta=eta, seed=("test_history", "hub", 1))
    return net, eta, refit.net_inputs(net, VERSION, START, END, net.node_sec)


def test_a_dominant_hub_keeps_its_fitness():
    """The first reading takes the hub for a weaker model than it is, because its child cannot name it twice; the revision does not, and the summed weight of the old models is right."""
    from rq2lib import history, history_slots, refit
    net, true, inp = hub_network()
    got = refit.pre_cutoff(inp, "pooled")
    degree = np.bincount(net.parent[net.t < CUT], minlength=net.n_nodes)
    assert degree.argmax() == 0 and degree[0] / degree.sum() > 0.4
    first, revised = history.read(inp, got, "M2", "pooled"), history_slots.read(inp, got, "M2", "pooled")
    assert revised["note"] == "" and first["eta"][0] < 0.85 * HUB_ETA and revised["eta"][0] == pytest.approx(HUB_ETA, rel=0.08)
    old = net.node_sec < CUT
    weight = lambda eta, a: float((eta * (degree + a))[old].sum())  # noqa: E731
    assert weight(revised["eta"], revised["a"]) == pytest.approx(weight(true, A), rel=0.06) and weight(first["eta"], first["a"]) < 0.9 * weight(true, A)
    assert revised["a"] == pytest.approx(A, rel=0.1)


EDGES, CURVE = (30.0, 120.0, 365.0), (1.0, 0.5, 0.2, 0.1)


def test_the_revision_reads_the_curve_of_m3(monkeypatch):
    """a, sigma and the age curve of a planted M3 come back together from a wrong start; the reference bin stays 1."""
    from rq2lib import age_group_params, history_slots, refit
    monkeypatch.setitem(age_group_params.GRIDS, "test", (EDGES, 0))
    monkeypatch.setattr(refit, "grid_of", lambda version, group: "test")
    net = load.simulate(schedule(), "M3", a=A, eta=("lognormal", SIGMA), aging=("piecewise", (0.0,) + EDGES, CURVE), seed=("test_history", "M3", 1))
    inp = refit.net_inputs(net, VERSION, START, END, net.node_sec)
    got = {"beta1": {"a": 0.5 * A, "spec": ("piecewise", (0.0,) + EDGES, (1.0, 0.7, 0.4, 0.3)), "note": ""}}
    mine = history_slots.read(inp, got, "M3", "pooled")
    assert mine["note"] == "" and mine["a"] == pytest.approx(A, rel=0.15) and mine["sigma"] == pytest.approx(SIGMA, rel=0.15)
    assert mine["spec"][:2] == ("piecewise", (0.0,) + EDGES) and mine["spec"][2][0] == pytest.approx(1.0) and np.allclose(mine["spec"][2], CURVE, rtol=0.25)
    old = net.node_sec < CUT
    assert (mine["eta"][~old] == 1.0).all() and mine["eta"][old].mean() == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError, match="no hit"):
        history_slots.read(inp, {"beta1": {"a": float("nan"), "spec": None, "note": "no hit in the reference bin"}}, "M3", "pooled")


# ---------------------------------------------------------------- what may enter
def test_every_model_has_a_value_and_no_later_link_enters():
    """On the four-family fixture: 1 without exposure before the cutoff and outside the family, a value of its own else, and the same to the last digit when later links go."""
    from rq2lib import groups, history, history_slots, refit
    inp = test_refit.original()
    later = test_refit.link_seconds(test_refit.fixture()[3]) >= CUT
    cut = test_refit.changed(later, "removed", 1)
    for group in ("pooled", "Gemma"):
        got = test_refit.pre_original(group)
        for rung in ("M2", "M3"):
            mine = history.read(inp, got, rung, group)
            assert mine["note"] == "" and np.isfinite(mine["eta"]).all() and (mine["eta"] > 0).all()
            absent = inp["rep"]["entry_sec"] >= CUT
            if group != "pooled":
                absent |= ~groups.family_mask(inp["net"], group)
            assert (mine["eta"][absent] == 1.0).all() and len(np.unique(mine["eta"])) > 100
            assert (mine["a"] == got["beta1"]["a"]) == (rung == "M3")   # the a of M3 is not read here
            again = history.read(cut, got, rung, group)
            assert np.array_equal(again["eta"], mine["eta"]) and again["a"] == mine["a"] and again["sigma"] == mine["sigma"]
            one, two = history_slots.read(inp, got, rung, group), history_slots.read(cut, got, rung, group)
            assert one["note"] == "" and np.array_equal(one["eta"], two["eta"]) and (one["a"], one["sigma"], one["spec"]) == (two["a"], two["sigma"], two["spec"])
            assert (one["eta"][absent] == 1.0).all()
    with pytest.raises(ValueError, match="M1"):
        history.read(inp, got, "M1", "pooled")
    none = {name: dict(part) for name, part in got.items()}
    none["kernel1"].update(a=float("nan"), note="no hits")
    with pytest.raises(ValueError, match="Gemma.*no hits"):
        history.read(inp, none, "M2", "Gemma")
    assert FAMILIES[3] == "Gemma" and refit.FORECAST_CUTOFF.startswith("2025-11")
