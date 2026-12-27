"""Leak tests of the point refits of the two hold-out tests, rq2lib/refit.py (MODEL-04; D-11, D-12, D-13), plan 08-10.

A forecast is only a test if no link it is scored on reaches a fit. The network here is simulated (four families, merges of two
families, dated, undated and late-dated parents). Held-out links are removed or moved to other parents, and the numbers that
bundle() returns must stay the same to the last digit; a control shows that the same change does move a fit that may see it.

Run from the repo root after activating the venv:  python -m pytest tests/test_refit.py -m "not data and not slow"
"""
import functools
import inspect
import shutil
from datetime import datetime, timezone

import numpy as np
import pytest

import load
import sim_helpers

FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
VERSION = "no_swarm"  # the fixture's label: a family's age grid is read from the committed group file under it
NEEDS_A_REFIT = {"kernel": (), "kernel1": ("M1", "M2"), "m2": ("M2",), "beta1": ("M3",), "joint": ("joint",)}
RUNGS = ("M0", "M1", "M2", "M3", "joint")


def sec(year, month, day=1):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


START, CUT, END = sec(2023, 1), sec(2025, 11), sec(2026, 11)


# ---------------------------------------------------------------- the simulated network
@functools.lru_cache(maxsize=None)
def fixture():
    """(node_sec, families, parent, child) of 14,000 models in time order; families is a bool array (model, family).

    A new model is either parentless or takes a parent of one family with weight (k + 1) x fitness x a decay in the parent's age;
    one in ten also takes a parent of a second family and then belongs to both, and so does every model below it (a model inherits
    the families of its parents). Two in a hundred parents are dated after their first child and one in a hundred is undated.
    """
    rng = np.random.default_rng(810)
    n, n_first = 14_000, 40
    when = np.sort(START + ((END - START) * rng.random(n - n_first) ** 0.65).astype(np.int64))
    node_sec = np.concatenate([START + np.arange(n_first) * 3600, np.maximum(when, START + n_first * 3600)])
    fam = np.zeros((n, 4), bool)
    fam[np.arange(n_first), np.arange(n_first) % 4] = True
    eta = np.exp(0.7 * rng.standard_normal(n))  # wide enough for a spread, narrow enough for five degree classes in every family
    degree = np.zeros(n)
    parent, child = [], []

    def pick(c, family):
        single = fam[:c, family] & (fam[:c].sum(axis=1) == 1)
        share = np.where(single, 1.0, np.where(fam[:c, family], 0.15, 0.0))
        w = share * (degree[:c] + 1.0) * eta[:c] * np.exp(-(node_sec[c] - node_sec[:c]) / (500 * 86400.0))
        return int(np.searchsorted(np.cumsum(w), rng.random() * w.sum(), side="right"))

    for c in range(n_first, n):
        first = int(rng.choice(4, p=(0.3, 0.25, 0.25, 0.2)))
        if rng.random() < 0.08:  # a new model without a parent
            fam[c, first] = True
            continue
        picked = [pick(c, first)]
        if rng.random() < 0.10:
            other = pick(c, int((first + 1 + rng.integers(3)) % 4))
            if other != picked[0]:
                picked.append(other)
        for p in picked:
            parent.append(p)
            child.append(c)
            degree[p] += 1
            fam[c] |= fam[p]
    parent, child = np.array(parent), np.array(child)
    node_sec = node_sec.copy()
    first_child = np.full(n, load.NO_TIME)
    np.minimum.at(first_child, parent, node_sec[child])
    parents = np.unique(parent)
    late = rng.choice(parents, size=len(parents) // 50, replace=False)
    node_sec[late] = np.minimum(first_child[late] + 5 * 86400, END - 1)
    undated = rng.choice(np.setdiff1d(parents, late), size=len(parents) // 100, replace=False)
    node_sec[undated] = load.NO_TIME
    return node_sec, fam, parent, child


def build(parent, child):
    """The Net of the fixture's models with the given links."""
    node_sec, fam, _, _ = fixture()
    ids = [f"m{i:05d}" for i in range(len(node_sec))]
    nodes = [(ids[i], None if node_sec[i] == load.NO_TIME else int(node_sec[i]), ";".join(f for j, f in enumerate(FAMILIES) if fam[i, j]),
              "u", False) for i in range(len(ids))]
    return sim_helpers.make_net(nodes, [(ids[p], ids[c], "finetune") for p, c in zip(parent, child)])


def link_seconds(child):
    return fixture()[0][child]


def moved(parent, child, which, seed):
    """parent with every link in `which` given another parent that is dated before the child and is not a parent of it already."""
    node_sec = fixture()[0]
    rng = np.random.default_rng(seed)
    out = parent.copy()
    taken = set(zip(parent.tolist(), child.tolist()))
    dated = np.flatnonzero(node_sec != load.NO_TIME)
    by_time = dated[np.argsort(node_sec[dated], kind="stable")]
    for e in np.flatnonzero(which):
        c = int(child[e])
        earlier = int(np.searchsorted(node_sec[by_time], node_sec[c], side="left"))
        while True:
            p = int(by_time[rng.integers(earlier)])
            if (p, c) not in taken and p != c:
                break
        out[e] = p
        taken.add((p, c))
    return out


def inputs_of(net):
    from rq2lib import refit
    return refit.net_inputs(net, VERSION, START, END, net.node_sec)


@functools.lru_cache(maxsize=None)
def original():
    """The inputs of the unchanged fixture network."""
    _, _, parent, child = fixture()
    return inputs_of(build(parent, child))


def changed(which, how, seed):
    """The inputs of the network with the links in `which` removed or moved to other parents; the models are unchanged."""
    _, _, parent, child = fixture()
    if how == "removed":
        return inputs_of(build(parent[~which], child[~which]))
    return inputs_of(build(moved(parent, child, which, seed), child))


def numbers(got):
    """Every number bundle() returns that a forecast would use, as text, so that two are equal only to the last digit."""
    values = [got["kernel"]["a"], got["kernel"]["beta"], got["kernel1"]["a"], got["m2"]["sigma"], got["beta1"]["a"], got["beta1"]["sigma"], got["joint"]["a"],
              got["joint"]["beta"]]
    for part in ("beta1", "joint"):
        values += list(got[part]["spec"][2]) if got[part]["spec"] is not None else []
    return [repr(float(v)) for v in values]


def estimated(got):
    """True when every part of a bundle has an estimate, so that equal numbers say something."""
    return not any(got[part]["note"] for part in NEEDS_A_REFIT)


@functools.lru_cache(maxsize=None)
def pre_original(group):
    from rq2lib import refit
    return refit.pre_cutoff(original(), group)


# ---------------------------------------------------------------- the cutoff
@pytest.mark.parametrize("how", ["removed", "moved"])
def test_no_later_link_reaches_a_fit(how):
    from rq2lib import refit
    _, _, parent, child = fixture()
    later = link_seconds(child) >= CUT
    assert later.sum() > 500 and (~later).sum() > 2000  # the mask keeps links on both sides
    inp = changed(later, how, seed=1)
    for group in ("pooled",) + FAMILIES:
        was = pre_original(group)
        assert estimated(was), (group, {part: was[part]["note"] for part in NEEDS_A_REFIT})
        assert numbers(refit.pre_cutoff(inp, group)) == numbers(was), group
        for rung in ("M2", "M3"):  # the history's fitness is a fit on earlier links too (D-12)
            assert np.array_equal(refit.history_eta(inp, was, rung, group), refit.history_eta(original(), was, rung, group)), (group, rung)
    assert numbers(refit.bundle(inp)) != numbers(refit.bundle(original()))  # the change does move a fit that may see these links


# ---------------------------------------------------------------- the left-out family
@functools.lru_cache(maxsize=None)
def left_out_original(family):
    from rq2lib import refit
    return refit.leave_out(original(), family)


@pytest.mark.parametrize("how", ["removed", "moved"])
@pytest.mark.parametrize("family", FAMILIES)
def test_left_out_family_does_not_reach_a_fit(family, how):
    from rq2lib import refit
    _, fam, parent, child = fixture()
    out = fam[:, FAMILIES.index(family)]
    onto_training = out[child] & ~out[parent]
    assert len(np.unique(child[onto_training])) >= 50  # left-out models with a parent in a training family
    held = out[parent] | out[child]
    was, inp = left_out_original(family), changed(held, how, seed=2)
    assert estimated(was), {part: was[part]["note"] for part in NEEDS_A_REFIT}
    assert numbers(refit.leave_out(inp, family)) == numbers(was)

    # control: the change moves the degree of training-family parents, and a node mask on the pooled network lets it through
    n = len(out)
    assert (np.bincount(original()["net"].parent, minlength=n)[~out] != np.bincount(inp["net"].parent, minlength=n)[~out]).any()
    pool = ~out & (fam.sum(axis=1) == 1)
    assert numbers(refit.bundle(inp, node_mask=pool)) != numbers(refit.bundle(original(), node_mask=pool))


@pytest.mark.parametrize("family", FAMILIES)
def test_training_network(family):
    from rq2lib import refit
    _, fam, parent, child = fixture()
    column = FAMILIES.index(family)
    out, many = fam[:, column], fam.sum(axis=1) > 1
    train = refit.training_inputs(original(), family)
    net = train["net"]
    index = np.array([int(i[1:]) for i in net.ids])
    assert np.array_equal(index, np.flatnonzero(~out))  # every model that does not belong to the family and no other
    assert (out & many).any() and not out[index].any()  # also none with a second family
    assert np.array_equal(np.bincount(net.child, minlength=net.n_nodes), np.bincount(child, minlength=len(out))[index])  # no parent lost

    pool = ~train["multi"]
    assert np.array_equal(pool, ~many[index])
    assert many[index][net.child].any()  # models of two training families are children
    assert (~pool[net.parent]).any()  # and have children themselves, which no parent pool counts
    got = refit.leave_out(original(), family)
    assert numbers(got) == numbers(refit.bundle(train, node_mask=pool))
    assert numbers(got) != numbers(refit.bundle(train))

    cut = train["cut"]
    assert cut == {"models": int(out.sum()), "models_multi": int((out & many).sum()), "links": int((out[parent] | out[child]).sum()),
                   "links_onto_training_parents": int((out[child] & ~out[parent]).sum())}
    assert min(cut.values()) > 0


def test_cutoff_is_fixed():
    from rq2lib import events, fitness_rule, holdout, refit
    assert refit.FORECAST_CUTOFF == "2025-11-01T00:00:00Z" and refit.FORECAST_END == events.WINDOW_END
    pre, post = holdout.cutoff_masks(original()["ctx"], refit.FORECAST_CUTOFF)  # refuses a second that is not a month bound
    assert pre.sum() == 34 and post.sum() == 12
    assert fitness_rule.CUTOFF == "2026-05-01T00:00:00Z" != refit.FORECAST_CUTOFF
    for function in (refit.pre_cutoff, refit.history_eta):
        assert not any("cutoff" in name for name in inspect.signature(function).parameters)  # no argument moves it


# ---------------------------------------------------------------- the history's fitness
def test_history_eta():
    """A case by hand: October is the only month before the cutoff, A gets children on 11 and 21 October, B none."""
    from rq2lib import refit
    day = lambda d: sec(2025, 10, d)  # noqa: E731
    nodes = [("A", day(1), "Llama", "u", False), ("B", day(1), "Llama", "u", False), ("c1", day(11), "Llama", "u", False),
             ("c2", day(21), "Llama", "u", False), ("d", sec(2025, 11, 5), "Llama", "u", False), ("e", sec(2025, 11, 9), "Llama", "u", False)]
    links = [("A", "c1", "finetune"), ("A", "c2", "finetune"), ("B", "d", "finetune"), ("B", "e", "finetune")]  # B's children come later
    net = sim_helpers.make_net(nodes, links)
    inp = refit.net_inputs(net, VERSION, day(1), sec(2025, 12), net.node_sec)
    phi = 0.5
    s = 1.0 / phi
    fine = {"a": 1.0, "beta": 1.0, "note": ""}
    got = {"kernel": dict(fine), "m2": {"sigma": float(np.sqrt(np.log1p(phi))), "phi": phi, "note": ""},
           "kernel1": dict(fine),
           "beta1": {"a": 1.0, "spec": ("piecewise", (0.0, 5.0), (1.0, 1.0)), "sigma": float(np.sqrt(np.log1p(phi))), "phi": phi, "note": ""}}
    # (k + a) x days: A 1 x 10 + 2 x 10 + 3 x 11 = 63, B 31, c1 21, c2 11; two hits, so E = 2 w / 126, one cohort with ratio 1
    mu = np.array([2 * 63 / 126, 2 * 31 / 126, 2 * 21 / 126, 2 * 11 / 126])
    want = (np.array([2, 0, 0, 0]) + s) / (mu + s)
    for rung in ("M2", "M3"):  # a flat age curve gives the plain estimate
        eta = refit.history_eta(inp, got, rung, "pooled")
        assert np.allclose(eta[:4], want, rtol=1e-12), rung
        assert np.array_equal(eta[4:], [1.0, 1.0])  # no exposure before the cutoff
    with pytest.raises(ValueError, match="M1"):
        refit.history_eta(inp, got, "M1", "pooled")


@pytest.mark.parametrize("group", ["pooled", "Gemma"])
def test_history_eta_of_every_model(group):
    from rq2lib import groups, refit
    inp = original()
    got = pre_original(group)
    for rung in ("M2", "M3"):
        eta = refit.history_eta(inp, got, rung, group)
        assert eta.shape == (inp["net"].n_nodes,) and np.isfinite(eta).all() and (eta > 0).all()
        absent = inp["rep"]["entry_sec"] >= CUT  # not in the pool before the cutoff
        if group != "pooled":
            absent |= ~groups.family_mask(inp["net"], group)
        assert (eta[absent] == 1.0).all() and len(np.unique(eta)) > 100
    assert not np.array_equal(refit.history_eta(inp, got, "M2", group), refit.history_eta(inp, got, "M3", group))


def test_family_history_eta_follows_its_spread():
    """Old models are read as the spread that new models draw from: under the age curve the month factors come from every model."""
    from rq2lib import agefit, aging_fitness, fitness, groups, holdout, refit
    inp = original()
    got = pre_original("Gemma")
    spec = got["beta1"]["spec"]
    _, ages = agefit.age_context(inp["net"], inp["rep"], inp["bounds"], inp["months"], VERSION, "t", edges_days=spec[1][1:])
    pre = holdout.cutoff_masks(inp["ctx"], refit.FORECAST_CUTOFF)[0]
    est = fitness.estimate_eta(aging_fitness.aged_ctx(inp["ctx"], ages, spec[2]), got["beta1"]["a"], 1.0, month_mask=pre,
                               cohort_family=inp["cohort_family"])
    read = est["in_pool"] & (inp["cohort_family"] == FAMILIES.index("Gemma"))
    assert fitness.fit_phi(est["n"][read], est["mu"][read])["phi"] == got["beta1"]["phi"]  # this is the reading of the spread
    want = np.where(groups.family_mask(inp["net"], "Gemma"), fitness.shrink(est["n"], est["mu"], got["beta1"]["phi"]), 1.0)
    assert np.allclose(refit.history_eta(inp, got, "M3", "Gemma"), want, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------- the offset of M1 and M2 (CR-02 of the Phase 8 review)
def test_the_offset_belongs_to_the_beta_that_is_grown():
    """The a of M1 and M2 maximises the likelihood of the same hits at beta 1, and M2's spread is the one read under that kernel."""
    from rq2lib import bootstrap, groups, holdout, kernel, refit
    inp = original()
    pre = holdout.cutoff_masks(inp["ctx"], refit.FORECAST_CUTOFF)[0]
    for group in ("pooled", "Gemma"):
        got = pre_original(group)
        members = None if group == "pooled" else groups.family_mask(inp["net"], group)
        p = bootstrap.row_data(inp["ctx"], node_mask=members, truncate=True, month_mask=pre, k_min=0)["p_fit"]
        best = kernel._loglik(p, got["kernel1"]["a"], 1.0)
        for other in (0.98 * got["kernel1"]["a"], 1.02 * got["kernel1"]["a"], got["kernel"]["a"]):
            assert kernel._loglik(p, other, 1.0) < best
        assert got["kernel1"]["n_hits"] == got["kernel"]["n_hits"]
        read = None if group == "pooled" else inp["cohort_family"] == FAMILIES.index(group)
        assert refit.spread_under(inp, got["kernel1"]["a"], 1.0, read, pre) == (got["m2"]["phi"], "")
        assert refit.spread_under(inp, got["kernel"]["a"], got["kernel"]["beta"], read, pre)[0] != got["m2"]["phi"]


# ---------------------------------------------------------------- settings and refits that are not usable
def test_settings_from():
    from rq2lib import ladder, refit
    got = pre_original("pooled")
    specs = {rung: refit.settings_from(got, rung, "no_swarm pooled") for rung in RUNGS}
    schedule = load.arrivals_like(original()["net"])
    for rung, spec in specs.items():
        assert tuple(spec) == ladder.SPEC_KEYS and spec["rung"] == rung
        net = ladder.grow(schedule, spec, ("test_refit", rung), step=0.05)
        assert net.n_edges > 0, rung
    assert specs["M0"]["a"] is None and specs["M0"]["eta"] is None
    assert specs["M1"]["a"] == specs["M2"]["a"] == got["kernel1"]["a"] != got["kernel"]["a"] and specs["M1"]["eta"] is None
    assert specs["M1"]["beta"] == specs["M2"]["beta"] == got["kernel1"]["beta"] == 1.0
    assert specs["M2"]["eta"] == ("lognormal", got["m2"]["sigma"]) and specs["M2"]["aging"] is None
    assert specs["M3"]["beta"] == 1.0 and specs["M3"]["a"] == got["beta1"]["a"] != got["kernel1"]["a"]
    assert specs["M3"]["aging"] == got["beta1"]["spec"] and specs["M3"]["eta"] == ("lognormal", got["beta1"]["sigma"])
    assert specs["joint"]["eta"] is None and specs["joint"]["aging"] == got["joint"]["spec"]
    assert specs["joint"]["a"] == got["joint"]["a"] and specs["joint"]["beta"] == got["joint"]["beta"]


@pytest.mark.parametrize("part, note, sigma", [
    ("kernel1", "no hits", None),
    ("kernel1", "a is on a bound of the kernel fit", None),
    ("kernel", "kernel point fit not converged", None),   # no rung of the hold-out tests grows with the free beta without aging
    ("joint", "fit did not converge", None),
    ("beta1", "no hit in the reference bin", None),
    ("m2", "", 0.049),
    ("beta1", "", 0.01),
])
def test_unusable_refits(part, note, sigma):
    from rq2lib import aging_sim, refit
    got = {name: dict(value) for name, value in pre_original("pooled").items()}
    got[part]["note"] = note
    if sigma is not None:
        got[part]["sigma"] = sigma
        assert sigma < aging_sim.SIGMA_PLANT_MIN
    reason_part = note or "too small to plant"
    for rung in RUNGS:
        ok, reason = refit.usable(got, rung)
        assert ok == (rung not in NEEDS_A_REFIT[part]), rung
        if ok:
            assert reason == ""
            spec = refit.settings_from(got, rung, "no_swarm Qwen")
            assert spec["rung"] == rung
        else:
            assert reason.startswith("no estimate: ") and reason_part in reason
            with pytest.raises(ValueError) as raised:
                refit.settings_from(got, rung, "no_swarm Qwen")
            message = str(raised.value)
            assert "no_swarm Qwen" in message and rung in message and reason in message
    for rung in ("M1p", "gamma"):
        with pytest.raises(ValueError, match=rung):
            refit.usable(got, rung)


def test_a_pool_without_a_hit_has_no_estimate():
    """The real chain on an empty parent pool: every refit says why, nothing raises and nothing else is taken in its place."""
    from rq2lib import refit
    got = refit.bundle(original(), node_mask=np.zeros(original()["net"].n_nodes, bool))
    assert all(got[part]["note"] for part in NEEDS_A_REFIT)
    assert np.isnan(got["kernel"]["a"]) and np.isnan(got["kernel1"]["a"]) and np.isnan(got["joint"]["a"]) and np.isnan(got["beta1"]["sigma"]) and got["joint"]["spec"] is None
    assert refit.usable(got, "M0") == (True, "")
    for rung in ("M1", "M2", "M3", "joint"):
        ok, reason = refit.usable(got, rung)
        assert not ok and "no hits" in reason


def test_writes_nothing(tmp_path, monkeypatch):
    """A refit is not a headline value: it writes no file, and the parameter files of Phases 5 to 7 are only read for a family's grid."""
    from rq2lib import refit
    real = load.results_dir("rq2") / "aging_groups.csv"
    copy = tmp_path / "rq2" / "aging_groups.csv"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(real, copy)
    monkeypatch.setenv("HFG_RESULTS", str(tmp_path))
    assert load.results_dir("rq2") == copy.parent
    refit.pre_cutoff(original(), "Llama")
    refit.leave_out(original(), "Llama")
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["aging_groups.csv"]
    assert copy.read_bytes() == real.read_bytes()
