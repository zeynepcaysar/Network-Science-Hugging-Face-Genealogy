"""Tests of rq2lib/forward_sim.py, the simulator that grows a network forward from a start state (D-11, D-12, MODEL-04), plan 08-09.

load.simulate starts from nothing and load.py is not changed, so forward_sim holds a copy of its batch loop. What this file proves
about the copy:
  * from an empty start it gives the arrays, the node table and the counters of load.simulate for every rule, at the default step,
    at a coarse step and at step 0, over the cases of the loop: a delayed root in the first second, ties, slots with three parents,
    undated slots, a root that never enters, the exact fallback after MAX_REDRAWS and a weight overflow;
  * a run cut at a batch boundary, its first part given back as history and the generator handed on, gives the links of the single
    run, so degree, depth, family labels, entry seconds and fitness of the history enter what follows;
  * the syntax tree of load.simulate has the recorded hash, so a change of that loop turns a test red.
About the start state of a loaded network at a cutoff (start_state, join_history):
  * the history holds what the links dated before the cutoff say and nothing else: parents, dates and the number of the later
    links can be changed without moving it;
  * what follows the cutoff is the observed arrivals (new roots, slots), and every model or link left out is counted;
  * the joined network keeps the links before the cutoff with their seconds, so validation.py reads it like any other.

Seeds are label tuples fixed here; nothing uses the global numpy random state. The new names are imported inside the test bodies.

Run from the repo root after activating the venv:  python -m pytest tests/test_forward_sim.py
"""
import ast
import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from sim_helpers import make_net

DAY = 86400
CUT, END = 100 * DAY, 200 * DAY  # the cutoff and the end of the window of the hand-built nets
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


# ---------------------------------------------------------------- the start state of a loaded network
def net_of(nodes, edges):
    """make_net from {id: (second or None, families)} and [(parent, child)]."""
    return make_net([(name, sec, families, f"org-{name}", False) for name, (sec, families) in nodes.items()],
                    [(p, c, "finetune") for p, c in edges])


HAND_NODES = {"r1": (0, "Llama"), "r2": (5 * DAY, "Qwen"), "a": (10 * DAY, "Llama"), "b": (20 * DAY, "Llama"),
              "m": (30 * DAY, "Llama;Qwen"), "p": (90 * DAY, "Gemma"), "q": (80 * DAY, "Gemma"), "early": (CUT - 1, "Qwen"),
              "late": (CUT, "Llama"), "nr": (120 * DAY, "Mistral"), "nc": (130 * DAY, "Mistral"), "mm": (140 * DAY, "Llama;Qwen"),
              "z": (150 * DAY, "Llama")}
HAND_EDGES = [("r1", "a"), ("a", "b"), ("r1", "m"), ("r2", "m"), ("p", "q"), ("r2", "early"), ("r1", "late"), ("nr", "nc"),
              ("r1", "mm"), ("r2", "mm"), ("b", "z")]


def named(state, parent, child):
    """(parent id, child id) pairs of schedule indices; history links only (both ends are roots of the schedule)."""
    ids = state["schedule"].root_ids
    return sorted((ids[p], ids[c]) for p, c in zip(parent.tolist(), child.tolist()))


def test_start_state_counts():
    from rq2lib import forward_sim
    net = net_of(HAND_NODES, HAND_EDGES)
    state = forward_sim.start_state(net, CUT, END)
    schedule, counts = state["schedule"], state["counts"]
    history = ["r1", "r2", "a", "b", "m", "p", "q", "early"]  # by entry second, then node order
    assert schedule.root_ids.tolist() == history + ["nr"]
    assert schedule.root_sec.tolist() == [0, 5 * DAY, 10 * DAY, 20 * DAY, 30 * DAY, 80 * DAY, 80 * DAY, CUT - 1, 120 * DAY]
    assert schedule.root_delayed.tolist() == [False, False, False, False, False, True, False, False, False]  # p was created after q
    assert state["degree"].tolist() == [2, 2, 1, 0, 0, 1, 0, 0, 0]  # the links of the cutoff second and later are not counted
    assert state["depth"].tolist() == [0, 0, 1, 2, 1, 0, 1, 1, 0]
    assert schedule.root_nodes["families"].tolist() == [HAND_NODES[name][1] for name in history + ["nr"]]
    link = state["history"]
    assert named(state, link["parent"], link["child"]) == sorted([("r1", "a"), ("a", "b"), ("r1", "m"), ("r2", "m"), ("p", "q"),
                                                                   ("r2", "early")])
    assert sorted(link["sec"].tolist()) == sorted([10 * DAY, 20 * DAY, 30 * DAY, 30 * DAY, 80 * DAY, CUT - 1])
    assert state["node"].tolist() == net.index_of(history).tolist()
    # one second earlier is history, the cutoff second is a slot
    assert schedule.slot_sec.tolist() == [CUT, 130 * DAY, 140 * DAY, 150 * DAY] and schedule.slot_m.tolist() == [1, 1, 2, 1]
    assert state["slot_node"].tolist() == net.index_of(["late", "nc", "mm", "z"]).tolist()
    assert schedule.slot_author.tolist() == ["org-late", "org-nc", "org-mm", "org-z"]
    assert (state["cutoff_sec"], state["end_sec"]) == (CUT, END)
    assert counts == {"history_models": 8, "history_links": 6, "new_roots": 1, "new_roots_at_first_child": 0, "slots": 4,
                      "slot_links": 5, "undated_children": 0, "undated_links": 0, "later_children": 0, "later_links": 0,
                      "later_roots": 0, "never_entering_roots": 0, "history_child_later_links": 0}
    for bad in ((CUT, CUT), (END, CUT), (CUT, load_no_time())):
        with pytest.raises(ValueError, match="cutoff"):
            forward_sim.start_state(net, *bad)


def load_no_time():
    import load
    return load.NO_TIME


def test_left_out_is_counted():
    from rq2lib import forward_sim
    nodes = {"r": (0, "Llama"), "a": (10 * DAY, "Llama"), "dc": (50 * DAY, "Llama"), "d": (150 * DAY, "Llama"),
             "s": (120 * DAY, "Llama"), "u": (None, "Llama"), "lc": (250 * DAY, "Llama"), "at_end": (END, "Llama"),
             "lr": (220 * DAY, "Llama"), "lrc": (230 * DAY, "Llama"), "nv": (None, "Llama")}
    # d is in the pool from 50 days on (its child), and its own parent link is dated after the cutoff
    edges = [("r", "a"), ("d", "dc"), ("r", "d"), ("r", "s"), ("r", "u"), ("r", "lc"), ("r", "at_end"), ("lr", "lrc")]
    net = net_of(nodes, edges)
    state = forward_sim.start_state(net, CUT, END)
    schedule, counts = state["schedule"], state["counts"]
    assert schedule.root_ids.tolist() == ["r", "a", "dc", "d", "nv"]
    assert schedule.root_sec.tolist() == [0, 10 * DAY, 50 * DAY, 50 * DAY, load_no_time()]
    assert state["slot_node"].tolist() == net.index_of(["s"]).tolist()
    assert counts == {"history_models": 4, "history_links": 2, "new_roots": 0, "new_roots_at_first_child": 0, "slots": 1,
                      "slot_links": 1, "undated_children": 1, "undated_links": 1, "later_children": 3, "later_links": 3,
                      "later_roots": 1, "never_entering_roots": 1, "history_child_later_links": 1}
    # every link of the network is in one place
    assert net.n_edges == sum(counts[k] for k in ("history_links", "slot_links", "undated_links", "later_links",
                                                  "history_child_later_links"))


def test_cycle_in_the_history_is_refused():
    from rq2lib import forward_sim
    net = net_of({"a": (10, "Llama"), "b": (20, "Llama")}, [("a", "b"), ("b", "a")])
    with pytest.raises(ValueError, match="cycle"):
        forward_sim.start_state(net, CUT, END)


def random_net(n=600, seed=1):
    """A random network around the cutoff: one root in seven, one to three parents from the models made before, families of the
    roots, and dates that now and then lie before the parent's (delayed parents, some of them across the cutoff). One such parent
    is planted: its child comes before the cutoff and its own parent link after it, the one way a later link can touch the history."""
    import load
    rng = load.rng_for("forward", "random-net", seed)
    sec = np.sort(rng.integers(0, END - 1, size=n))
    early = rng.random(n) < 0.06
    sec = np.where(early, np.maximum(sec - rng.integers(0, 60 * DAY, size=n), 0), sec)
    nodes, edges = {}, []
    for i in range(n):
        root = i < 4 or rng.random() < 1 / 7
        nodes[f"n{i:04d}"] = (int(sec[i]), ("Llama", "Mistral", "Qwen", "Gemma")[i % 4] if root else "Llama")
        if not root:
            m = int(rng.choice([1, 2, 3], p=[0.85, 0.1, 0.05]))
            edges += [(f"n{p:04d}", f"n{i:04d}") for p in sorted(rng.choice(i, size=min(m, i), replace=False).tolist())]
    nodes["late-parent"] = (CUT + 10 * DAY, "Llama")
    nodes["early-child"] = (CUT - 10 * DAY, "Llama")
    edges += [("n0001", "late-parent"), ("late-parent", "early-child")]
    return nodes, edges


def history_part(state):
    """Everything the start state says about the history, by id."""
    schedule, link = state["schedule"], state["history"]
    h = state["counts"]["history_models"]
    ids = schedule.root_ids
    links = sorted((ids[p], ids[c], int(r), int(t)) for p, c, r, t in zip(link["parent"], link["child"], link["rel"], link["sec"]))
    return (ids[:h].tolist(), schedule.root_sec[:h].tolist(), schedule.root_delayed[:h].tolist(), state["degree"][:h].tolist(),
            state["depth"][:h].tolist(), links, state["node"].tolist(), state["counts"]["history_links"])


def test_no_later_link_leaks():
    """Parents, dates after the cutoff and the number of all later links can change without moving the history (T-08-20)."""
    import load
    from rq2lib import forward_sim
    nodes, edges = random_net()
    state = forward_sim.start_state(net_of(nodes, edges), CUT, END)
    assert state["counts"]["history_child_later_links"] > 0
    before = history_part(state)
    order = list(nodes)
    later = [(p, c) for p, c in edges if nodes[c][0] >= CUT]
    earlier = [(p, c) for p, c in edges if nodes[c][0] < CUT]
    assert len(later) > 100 and len(earlier) > 100
    assert any(nodes[p][0] >= CUT for p, _ in earlier)  # a delayed parent across the cutoff is among the cases
    rng = load.rng_for("forward", "leak")

    def other_parents(child, count):
        at = order.index(child)
        return [(order[p], child) for p in rng.choice(at, size=min(count, at), replace=False).tolist()]

    children = sorted({c for _, c in later})
    rewired = earlier + [e for c in children for e in other_parents(c, sum(1 for _, x in later if x == c))]
    moved_dates = {name: (int(rng.integers(CUT, END)) if sec >= CUT else sec, fam) for name, (sec, fam) in nodes.items()}
    fewer = earlier + later[::3]
    more = earlier + [e for c in children for e in other_parents(c, 4)]
    for name, variant in {"parents": (nodes, rewired), "dates": (moved_dates, edges), "fewer": (nodes, fewer), "more": (nodes, more),
                          "none": (nodes, earlier)}.items():
        net = net_of(*variant)
        assert history_part(forward_sim.start_state(net, CUT, END)) == before, name


def test_undated_root_with_a_later_child_is_not_history():
    from rq2lib import forward_sim
    nodes = {"r": (0, "Llama"), "u": (None, "Qwen"), "c": (130 * DAY, "Qwen"), "v": (None, "Gemma"), "w": (40 * DAY, "Gemma")}
    state = forward_sim.start_state(net_of(nodes, [("u", "c"), ("v", "w"), ("r", "c")]), CUT, END)
    schedule, counts = state["schedule"], state["counts"]
    # v's first child is before the cutoff, so it is history from that second on; u's comes later, so it arrives then
    assert schedule.root_ids.tolist() == ["r", "v", "w", "u"]
    assert schedule.root_sec.tolist() == [0, 40 * DAY, 40 * DAY, 130 * DAY]
    assert schedule.root_delayed.tolist() == [False, True, False, True]
    assert counts["history_models"] == 3 and counts["new_roots"] == 1 and counts["new_roots_at_first_child"] == 1


def shares(state, sim, name):
    """Share of the simulated links that go to the history model `name`."""
    at = state["schedule"].root_ids.tolist().index(name)
    return float(np.mean(sim.parent == at))


def test_history_enters_the_weights():
    import load
    from rq2lib import forward_sim
    n_slots, step = 20000, load.SIM_STEP
    nodes = {"hub": (0, "Llama"), "other": (0, "Qwen")}
    nodes.update({f"c{i:04d}": (i + 1, "Llama") for i in range(1000)})
    nodes.update({f"s{i:05d}": (CUT, "Qwen") for i in range(n_slots)})  # one second: one batch, so the draws are independent
    edges = [("hub", f"c{i:04d}") for i in range(1000)] + [("other", f"s{i:05d}") for i in range(n_slots)]
    state = forward_sim.start_state(net_of(nodes, edges), CUT, END)
    schedule = state["schedule"]
    kwargs = dict(step=step, degree=state["degree"], depth=state["depth"], start_sec=CUT, seed=("forward", "weights"))

    def check(sim, expected, name):
        assert sim.meta["n_batches"] == 1 and sim.n_edges == n_slots
        assert abs(shares(state, sim, name) - expected) < 4 * np.sqrt(expected * (1 - expected) / n_slots)

    # M1, a = 1: the hub weighs 1,001 of 2,002 (1,000 children and the other root weigh 1 each)
    sim = forward_sim.simulate_forward(schedule, "M1", a=1.0, **kwargs)
    check(sim, 1001 / 2002, "hub")
    picked = sim.child[sim.parent == schedule.root_ids.tolist().index("hub")]
    assert set(sim.nodes["families"].to_numpy()[picked]) == {"Llama"} and set(sim.nodes["depth"].to_numpy()[picked]) == {1}
    assert shares(state, forward_sim.simulate_forward(schedule, "M1", a=1.0, step=step, start_sec=CUT, seed=("forward", "weights")),
                  "hub") < 0.01  # without the degrees of the history the hub is one model among 1,002
    # fitness 5 for one history model
    eta = np.ones(schedule.n_nodes)
    eta[schedule.root_ids.tolist().index("hub")] = 5.0
    check(forward_sim.simulate_forward(schedule, "M2", a=1.0, eta=eta, **kwargs), 5005 / 6006, "hub")
    # the entry seconds of the history give the ages: the hub is 100 days old, the children of the last seconds too
    young = forward_sim.simulate_forward(schedule, "M3", a=1.0, eta=np.ones(schedule.n_nodes),
                                         aging=("piecewise", (0, 100), (1.0, 0.0)), **kwargs)
    assert shares(state, young, "hub") == 0.0 and young.n_edges == n_slots


def test_join_history():
    import load
    from rq2lib import forward_sim, validation
    nodes, edges = random_net(seed=2)
    net = net_of(nodes, edges)
    state = forward_sim.start_state(net, CUT, END)
    schedule, counts = state["schedule"], state["counts"]
    h, n_r = counts["history_models"], schedule.n_roots
    sim = forward_sim.simulate_forward(schedule, "M3", a=1.0, eta=("lognormal", 0.5), aging=("piecewise", (0, 1), (1.0, 0.0)),
                                       step=load.SIM_STEP, seed=("forward", "join"), degree=state["degree"], depth=state["depth"],
                                       start_sec=CUT)
    joined = forward_sim.join_history(sim, state)
    assert joined.n_nodes == schedule.n_nodes == h + counts["new_roots"] + counts["slots"] + counts["never_entering_roots"]
    assert sim.meta["n_edges_short"] > 0  # a curve that ends after one day leaves some slots without enough parents
    assert joined.n_edges == counts["history_links"] + counts["slot_links"] - sim.meta["n_edges_short"]
    indeg = np.bincount(joined.child, minlength=joined.n_nodes)
    assert (indeg[n_r:] <= schedule.slot_m).all() and int((schedule.slot_m - indeg[n_r:]).sum()) == sim.meta["n_edges_short"]

    def links_before(n):
        keep = n.t < CUT
        return sorted((n.ids[p], n.ids[c], int(t)) for p, c, t in zip(n.parent[keep], n.child[keep], n.t[keep]))

    assert links_before(joined) == links_before(net) and len(links_before(net)) == counts["history_links"]
    # a delayed child keeps its own second on its history links, and the pool rule reads the joined history as it read the past
    delayed_children = [c for c in state["history"]["child"].tolist() if joined.node_sec[c] > schedule.root_sec[c]]
    assert delayed_children
    np.testing.assert_array_equal(load.pool_entry(joined)[0][:h], schedule.root_sec[:h])
    np.testing.assert_array_equal(joined.nodes["depth"].to_numpy(np.int64), validation.node_depth(joined))
    has_parent = indeg > 0
    np.testing.assert_array_equal(joined.nodes["is_root"].to_numpy(bool), (np.arange(joined.n_nodes) < n_r) & ~has_parent)
    assert (joined.meta["source"], joined.meta["start"], joined.meta["cutoff"]) == ("sim", "history", CUT)
    assert joined.meta["aging"] == sim.meta["aging"] and joined.meta["n_edges_short"] == sim.meta["n_edges_short"]
    np.testing.assert_array_equal(joined.nodes["eta"].to_numpy(float), sim.nodes["eta"].to_numpy(float))
    assert 0 < validation.leaf_share(joined, since=CUT) <= 1 and 0 < validation.top_share(joined, since=CUT) <= 1
    with pytest.raises(ValueError, match="start state"):
        forward_sim.join_history(load.simulate(load.synthetic_arrivals(10), "M1"), state)


def test_family_without_new_roots():
    import load
    from rq2lib import forward_sim
    nodes = {"r": (0, "Llama"), "a": (10 * DAY, "Llama"), "b": (120 * DAY, "Llama"), "c": (130 * DAY, "Llama")}
    state = forward_sim.start_state(net_of(nodes, [("r", "a"), ("a", "b"), ("r", "c")]), CUT, END)
    assert state["counts"]["new_roots"] == 0 and state["schedule"].n_roots == 2
    sim = forward_sim.simulate_forward(state["schedule"], "M1", a=1.0, step=load.SIM_STEP, seed=("forward", "family"),
                                       degree=state["degree"], depth=state["depth"], start_sec=CUT)
    joined = forward_sim.join_history(sim, state)
    assert joined.n_edges == 3 and set(joined.nodes["families"]) == {"Llama"}
