"""Tests of rq2lib/forward_sim.py, the simulator that grows a network forward from a start state (D-11, D-12, MODEL-04), plan 08-09.

load.simulate starts from nothing and load.py is not changed, so forward_sim holds a copy of its batch loop. What this file proves
about the copy:
  * from an empty start it gives the arrays, the node table and the counters of load.simulate for every rule, at the default step,
    at a coarse step and at step 0, over the cases of the loop: a delayed root in the first second, ties, slots with three parents,
    undated slots, a root that never enters, the exact fallback after MAX_REDRAWS and a weight overflow;
  * a run cut at a batch boundary, its first part given back as history and the generator handed on, gives the links of the single
    run, so degree, depth, family labels, entry seconds and fitness of the history enter what follows;
  * the syntax tree of load.simulate has the recorded hash, so a change of that loop turns a test red.

Seeds are label tuples fixed here; nothing uses the global numpy random state. The new names are imported inside the test bodies.

Run from the repo root after activating the venv:  python -m pytest tests/test_forward_sim.py
"""
import ast
import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

DAY = 86400
T0 = 1_600_000_000
COARSE = 0.02  # a step at which the test schedule draws in batches of many arrivals
COUNTERS = ("n_batches", "n_bootstrap_edges", "n_m_capped", "n_edges_short", "n_fallback_slots", "n_aging_rebases", "n_undated_slots",
            "n_never_entering_roots")
RECORDED = ("source", "rule", "a", "beta", "eta", "aging", "step", "seed", "numpy", "schedule")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma", "Llama;Qwen", "Llama", "Gemma")
CURVE_EDGES = (0, 1, 3, 7, 14, 30, 60, 90, 180, 270, 365, 730)  # the 12 age bins of Phase 7, in days
CURVE = (2.4, 1.9, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.45, 0.35, 0.2, 0.1)
N_PARITY_SLOTS = 4000  # above 3,200 events the default step draws more than one arrival in a batch


# ---------------------------------------------------------------- the schedule
def parity_schedule():
    """4,000 slots over 800 days with ties, one to three parents, five undated slots; seven roots, one delayed in the first
    second and one that never enters; family labels, ids, authors and swarm flags."""
    import load
    rng = load.rng_for("forward", "parity")
    n_slots, n_undated = N_PARITY_SLOTS, 5
    dated = np.sort(rng.integers(0, 800 * DAY, size=n_slots - n_undated)) // 21600 * 21600 + T0
    dated[:3] = T0  # the first second: a delayed root and three slots, two of which bootstrap from it
    dated = np.sort(dated)
    slot_sec = np.concatenate([dated, np.full(n_undated, load.NO_TIME)])
    slot_m = rng.choice([1, 2, 3], size=n_slots, p=[0.9, 0.06, 0.04])
    slot_m[-5:] = [1, 3, 1, 2, 1]
    root_sec = np.array([T0, T0 + 40 * DAY, T0 + 40 * DAY, T0 + 100 * DAY, T0 + 300 * DAY, T0 + 500 * DAY, load.NO_TIME])
    n_roots = len(root_sec)
    nodes = pd.DataFrame({"families": pd.Series(FAMILIES, dtype="str"), "author": pd.Series([f"org{i}" for i in range(n_roots)], dtype="str"),
                          "is_swarm": np.zeros(n_roots, bool)})
    delayed = np.zeros(n_roots, bool)
    delayed[0] = True
    return load.Schedule(root_sec, slot_sec, slot_m, root_ids=[f"root{i}" for i in range(n_roots)], root_delayed=delayed, root_nodes=nodes,
                         slot_rel=rng.integers(0, 5, size=int(slot_m.sum())).astype(np.int8),
                         slot_author=np.array([f"u{i % 37}" for i in range(n_slots)], dtype=object),
                         slot_is_swarm=np.arange(n_slots) % 11 == 0, meta={"source": "parity test"})


def fitness_array(n):
    """Fixed positive fitness for n nodes."""
    import load
    return np.exp(0.6 * load.rng_for("forward", "fitness", n).standard_normal(n))


PARITY = {
    "M0": lambda n: {"rule": "M0"},
    "M1": lambda n: {"rule": "M1", "a": 0.3},
    "M1p": lambda n: {"rule": "M1p", "a": 0.1, "beta": 1.2},
    "M2": lambda n: {"rule": "M2", "a": 1.0, "eta": ("lognormal", 0.5)},
    "M3-steps": lambda n: {"rule": "M3", "a": 0.1, "eta": ("lognormal", 0.5), "aging": ("piecewise", CURVE_EDGES, CURVE)},
    "beta0-array": lambda n: {"beta": 0.0, "eta": fitness_array(n)},
    "M3-exp": lambda n: {"rule": "M3", "a": 1.0, "eta": fitness_array(n), "aging": ("exp", 12.0)},
    "power": lambda n: {"beta": 1.0, "a": 0.5, "aging": ("power", 1.0)},
}


def assert_same(got, want):
    """Every array, the node table, the settings and the counters of two simulated nets are equal."""
    for name in ("ids", "node_sec", "parent", "child", "rel", "t"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    pd.testing.assert_frame_equal(got.nodes, want.nodes, check_exact=True)  # depth, families and eta among the columns
    for key in RECORDED + COUNTERS:
        assert got.meta[key] == want.meta[key], (key, got.meta[key], want.meta[key])


# ---------------------------------------------------------------- the empty start
@pytest.mark.parametrize("step", [None, COARSE, 0.0], ids=["default", "coarse", "step0"])
@pytest.mark.parametrize("name", list(PARITY))
def test_empty_start_equals_load_simulate(name, step):
    import load
    from rq2lib import forward_sim
    schedule = parity_schedule()
    kwargs, seed = PARITY[name](schedule.n_nodes), ("forward", name)
    want = load.simulate(schedule, seed=seed, **kwargs) if step is None else load.simulate(schedule, step=step, seed=seed, **kwargs)
    got = forward_sim.simulate_forward(schedule, step=load.SIM_STEP if step is None else step, seed=seed, **kwargs)
    assert_same(got, want)
    # the cases the schedule is built for are reached
    assert want.meta["n_bootstrap_edges"] > 0 and want.meta["n_undated_slots"] == 5 and want.meta["n_never_entering_roots"] == 1
    assert np.bincount(want.child).max() == 3
    if step != 0.0:
        assert want.meta["n_batches"] < load.simulate(schedule, step=0, seed=seed, **kwargs).meta["n_batches"]


def test_step_has_no_default():
    import load
    from rq2lib import forward_sim
    with pytest.raises(TypeError, match="step"):
        forward_sim.simulate_forward(load.synthetic_arrivals(20), "M1", seed=("forward", "no-step"))


def test_fallback_draw_matches():
    """a = 1e-6 concentrates the weights: slots reach MAX_REDRAWS and the exact fallback finishes them, in both engines alike."""
    import load
    from rq2lib import forward_sim
    schedule = load.synthetic_arrivals(1000, m=3)
    want = load.simulate(schedule, "M1", a=1e-6)  # no seed: the default label of both is ("simulate", n_nodes)
    got = forward_sim.simulate_forward(schedule, "M1", a=1e-6, step=load.SIM_STEP)
    assert want.meta["n_fallback_slots"] >= 1
    assert_same(got, want)


def test_overflow_is_reported():
    import load
    from rq2lib import forward_sim
    schedule = load.synthetic_arrivals(10000)
    with pytest.raises(ValueError, match="overflow") as want:
        load.simulate(schedule, "M1p", beta=200.0, seed=("forward", "overflow"))
    with pytest.raises(ValueError) as got:
        forward_sim.simulate_forward(schedule, "M1p", beta=200.0, step=load.SIM_STEP, seed=("forward", "overflow"))
    assert str(got.value) == str(want.value)


# ---------------------------------------------------------------- the split run
def engine_order(schedule):
    """(node index of every event, its second): entering roots and slots by (second, roots before slots, node index), as in load.simulate."""
    import load
    sec = np.concatenate([schedule.root_sec, schedule.slot_sec])
    node = np.arange(schedule.n_nodes)
    entering = node[(node >= schedule.n_roots) | (sec != load.NO_TIME)]
    order = entering[np.lexsort((entering, entering >= schedule.n_roots, sec[entering]))]
    return order, sec[order]


def batch_starts(et, step):
    """First event of every batch over the dated events, by the batch rule of load.simulate."""
    import load
    n_dated = int(np.searchsorted(et, load.NO_TIME, side="left"))
    starts, i = [], 0
    while i < n_dated:
        starts.append(i)
        n_el = int(np.searchsorted(et, et[i], side="left"))
        j = i + 1 if step == 0.0 else int(np.searchsorted(et, et[min(i + max(1, int(step * n_el)), n_dated) - 1], side="right"))
        i = j
    return starts


def part_of(schedule, roots, slots, root_nodes):
    """The Schedule of some nodes of a schedule: `roots` are node indices taken as roots (in this order), `slots` node indices of slots."""
    import load
    sec = np.concatenate([schedule.root_sec, schedule.slot_sec])
    place = np.asarray(slots, np.int64) - schedule.n_roots
    offset = np.cumsum(schedule.slot_m) - schedule.slot_m
    rel = np.concatenate([np.zeros(0, np.int8)] + [schedule.slot_rel[offset[s]:offset[s] + schedule.slot_m[s]] for s in place.tolist()])
    return load.Schedule(sec[roots], sec[slots], schedule.slot_m[place], root_ids=[f"node{v}" for v in roots], root_nodes=root_nodes,
                         slot_rel=rel, slot_author=schedule.slot_author[place], slot_is_swarm=schedule.slot_is_swarm[place])


@pytest.mark.parametrize("step", [0.0, COARSE], ids=["step0", "coarse"])
@pytest.mark.parametrize("name", ["M0", "M1", "M1p", "M2-array", "M3-steps", "M3-exp-long"])
def test_split_run_equals_single_run(name, step):
    import load
    from rq2lib import forward_sim
    schedule = parity_schedule()
    n, n_r = schedule.n_nodes, schedule.n_roots
    eta = fitness_array(n)
    kwargs = {"M0": {"rule": "M0"}, "M1": {"rule": "M1", "a": 0.3}, "M1p": {"rule": "M1p", "a": 0.1, "beta": 1.2},
              "M2-array": {"rule": "M2", "a": 1.0, "eta": eta},
              "M3-steps": {"rule": "M3", "a": 0.1, "eta": eta, "aging": ("piecewise", CURVE_EDGES, CURVE)},
              # tau of 1,000 days over 800 days: no rebase, so both runs hold the same factors exp((t_i - t_first) / tau)
              "M3-exp-long": {"rule": "M3", "a": 1.0, "eta": eta, "aging": ("exp", 1000.0)}}[name]
    labels = ("forward", "split", name)
    of = lambda part: {**kwargs, "eta": eta[part]} if "eta" in kwargs else kwargs  # the fitness array follows the nodes  # noqa: E731
    single = forward_sim.simulate_forward(schedule, step=step, seed=labels, **of(np.arange(n)))

    order, et = engine_order(schedule)
    starts = [i for i in batch_starts(et, step) if et[i - 1] < et[i]]  # a cut needs a new second
    at = min(starts, key=lambda i: abs(i - len(et) // 2))  # batches grow at a coarse step: the middle event, not the middle batch
    cut = int(et[at])
    past = order[:at]
    nodes = single.nodes[["families", "author", "is_swarm"]]

    early_roots, early_slots = past[past < n_r], past[past >= n_r]
    early = part_of(schedule, early_roots, early_slots, nodes.iloc[early_roots].reset_index(drop=True))
    early_node = np.concatenate([early_roots, early_slots])
    rng = load.rng_for(*labels)
    first = forward_sim.simulate_forward(early, step=step, seed=labels, rng=rng, **of(early_node))

    sec = np.concatenate([schedule.root_sec, schedule.slot_sec])
    new_roots = np.array([v for v in range(n_r) if sec[v] >= cut], np.int64)
    late_slots = np.array([v for v in range(n_r, n) if sec[v] >= cut], np.int64)
    roots = np.concatenate([past, new_roots])  # the history in the order of the single run, then the roots still to come
    late_node = np.concatenate([roots, late_slots])
    late = part_of(schedule, roots, late_slots, nodes.iloc[roots].reset_index(drop=True))
    where = np.full(n, -1, np.int64)
    where[early_node] = np.arange(len(early_node))  # node of the single run -> node of the first part
    degree = np.zeros(len(roots), np.int64)
    degree[:at] = np.bincount(first.parent, minlength=first.n_nodes)[where[past]]
    depth = np.zeros(len(roots), np.int64)
    depth[:at] = first.nodes["depth"].to_numpy(np.int64)[where[past]]
    second = forward_sim.simulate_forward(late, step=step, seed=labels, rng=rng, degree=degree, depth=depth, start_sec=cut, **of(late_node))

    def links(parent, child, rel):
        order_ = np.lexsort((parent, child))
        return np.stack([parent[order_], child[order_], rel[order_]])

    got = links(np.concatenate([early_node[first.parent], late_node[second.parent]]),
                np.concatenate([early_node[first.child], late_node[second.child]]), np.concatenate([first.rel, second.rel]))
    np.testing.assert_array_equal(got, links(single.parent, single.child, single.rel))
    assert first.n_edges > 500 and second.n_edges > 500
    assert first.meta["n_batches"] + second.meta["n_batches"] == single.meta["n_batches"]
    for column in ("depth", "families"):  # what follows the cut is labelled through the history
        np.testing.assert_array_equal(second.nodes[column].to_numpy()[len(roots):], single.nodes[column].to_numpy()[late_slots], err_msg=column)


def test_start_arguments_are_checked():
    """A start state that the loop would read wrongly or skip silently is refused."""
    import load
    from rq2lib import forward_sim
    schedule = load.Schedule([0, 0, 50], [10, 20])
    run = lambda **kw: forward_sim.simulate_forward(schedule, "M1", step=0.0, seed=("forward", "args"), **kw)  # noqa: E731
    for name in ("degree", "depth"):
        for bad in ([1, 0], [1, 0, 0, 0], [-1, 0, 0], [0.5, 0, 0]):
            with pytest.raises(ValueError, match=name):
                run(start_sec=10, **{name: bad})
        with pytest.raises(ValueError, match=name):
            run(**{name: [1, 0, 0]})  # a history without the second it ends at
        with pytest.raises(ValueError, match=name):
            run(start_sec=10, **{name: [0, 0, 1]})  # the third root enters after the start: it has no history
    with pytest.raises(ValueError, match="start_sec"):
        run(start_sec=11)  # the slot at second 10 would never attach
    assert run(start_sec=10, degree=[2, 0, 0], depth=[0, 1, 0]).n_edges == 2


# ---------------------------------------------------------------- the copy
def syntax_hash(function):
    """sha256 of the syntax tree of a function, its docstring left out: comments and layout do not count, any change of the code does."""
    tree = ast.parse(inspect.getsource(function)).body[0]
    if ast.get_docstring(tree) is not None:
        tree.body = tree.body[1:]
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


def test_no_drift():
    import load
    from rq2lib import forward_sim
    assert syntax_hash(load.simulate) == forward_sim.COPIED_FROM, (
        "load.simulate changed since rq2lib.forward_sim copied its loop: compare the two, carry the change over and record the new hash")
