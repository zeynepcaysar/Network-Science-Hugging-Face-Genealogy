"""Growth forward from an observed network: load.simulate with a memory (D-11, D-12, MODEL-04).

load.simulate grows from nothing, the forecast needs a network that already exists. A start state is an ordinary load.Schedule
whose first roots are the models that are in the pool already (the history), with their entry seconds, ids and node rows, plus
for each of them the number of children it has and its depth. New roots and new slots follow as in load.arrivals_like.

simulate_forward is a copy of the batch loop of load.simulate that calls the private helpers of load.py; load.py is not changed.
Three things differ: the weights of the history start at eta (degree + a)^beta, its depths start at `depth`, and the first batch
is the first event at or after `start_sec`. With no history it is load.simulate, array for array (tests/test_forward_sim.py).
COPIED_FROM records the loop that was copied: an edit of load.simulate turns test_no_drift red and asks for a new comparison.

    sim = forward_sim.simulate_forward(schedule, "M1", a=a, step=step, seed=labels, degree=degree, depth=depth, start_sec=cutoff)
"""
import numpy as np

import load

COPIED_FROM = "bc03433de16f55fdb42aab7568b923ddb578be480021afc5d67fcbf8fd22b352"  # sha256 of the syntax tree of load.simulate, docstring left out


# ---------------------------------------------------------------- the simulator
def _of_history(values, name, schedule, start_sec):
    """values as int64, one per root of the schedule (None: zeros); a value above 0 only for a root that is in the pool before start_sec."""
    n_r = schedule.n_roots
    if values is None:
        return np.zeros(n_r, np.int64)
    out = np.asarray(values)
    if out.shape != (n_r,) or not np.issubdtype(out.dtype, np.integer) or (out < 0).any():
        raise ValueError(f"{name} needs one integer >= 0 per root of the schedule ({n_r} roots)")
    held = out != 0
    if held.any() and (start_sec is None or (schedule.root_sec[held] >= start_sec).any()):
        raise ValueError(f"{name} describes the history: a root with a value above 0 needs a root_sec before start_sec")
    return out.astype(np.int64)


def simulate_forward(schedule, rule=None, *, step, a=1.0, beta=None, eta=None, aging=None, seed=None, degree=None, depth=None,
                     start_sec=None, rng=None):
    """Grow a network on a schedule from a start state and return it as a Net (the history roots carry no links: see join_history).

    rule, a, beta, eta, aging and seed mean what they mean in load.simulate, and the draws, batches and counters are its own.
    step has no default, unlike there, so that a caller who forgets the committed step gets a TypeError. degree and depth give,
    for every root of the schedule, the number of its children and its distance to the nearest root at start_sec (None: zeros).
    start_sec is the second the history ends at: the first batch is the first event at or after it, and no slot may lie before
    it (it would never attach). None is the empty start. eta, as an array, holds one value per node in schedule order, the
    history included. rng replaces rng_for(*labels) for the parent draws; it is for the continuation test only and no stage
    passes it.
    """
    rule_name, a, beta = load._check_sim_args(rule, a, beta, eta, aging, step)
    if not isinstance(schedule, load.Schedule):
        raise TypeError("schedule must be a load.Schedule")
    step = float(step)
    aging = load._check_aging(aging)
    labels = load._seed_labels(seed, ("simulate", schedule.n_nodes))
    rng = load.rng_for(*labels) if rng is None else rng
    n_r, n_s = schedule.n_roots, schedule.n_slots
    n = n_r + n_s
    if start_sec is not None:
        start_sec = int(start_sec)
        if start_sec >= load.NO_TIME:
            raise ValueError("start_sec must be a dated second")
        if n_s and schedule.slot_sec[0] < start_sec:
            raise ValueError("a slot is earlier than start_sec: it would never attach")
    degree = _of_history(degree, "degree", schedule, start_sec)
    root_depth = _of_history(depth, "depth", schedule, start_sec)
    eta_node, eta_meta = load._eta_values(eta, n, load.rng_for(*labels, "eta"))
    fam_names, root_mask = load._family_masks(schedule)
    mask = np.concatenate([root_mask, np.zeros(n_s, np.int64)])
    depth = np.concatenate([root_depth, np.zeros(n_s, np.int64)])

    # merged event stream: entering roots and all slots, sorted by (second, roots before slots, node index)
    node_sec = np.concatenate([schedule.root_sec, schedule.slot_sec])
    is_slot = np.arange(n) >= n_r
    entering = np.flatnonzero(np.concatenate([schedule.root_sec != load.NO_TIME, np.ones(n_s, bool)]))
    eng = entering[np.lexsort((entering, is_slot[entering], node_sec[entering]))]  # engine position -> node index
    et, ek = node_sec[eng], is_slot[eng]
    eta_ev = None if eta_node is None else eta_node[eng]  # fitness by engine position
    uniform = beta == 0.0 and eta_ev is None and aging is None  # equal weights: floor(u * pool) instead of a cumulative-weight search
    exp_aging = aging is not None and aging[0] == "exp"  # factorised: each node's factor is computed once, not once per batch (D-34)
    n_events = len(eng)
    n_dated = int(np.searchsorted(et, load.NO_TIME, side="left"))
    first_group = int(np.searchsorted(et, et[0], side="right")) if n_events else 0
    first_roots = int(np.count_nonzero(~ek[:first_group]))  # roots entering in the first second (they come first in the stream)
    offset = np.cumsum(schedule.slot_m) - schedule.slot_m  # start of each slot's rel codes
    deg = np.concatenate([degree, np.zeros(n_s, np.int64)])[eng]
    w0 = np.zeros(n_events, np.float64)  # base weight (k + a)^beta of the events, updated for changed parents only
    g_exp = np.zeros(n_events if exp_aging else 0, np.float64)  # exp aging: factor exp((t_i - t_ref)/tau) of the nodes aged so far
    w_exp = np.zeros(n_events if exp_aging else 0, np.float64)  # exp aging: w0 * g_exp, the weights a batch sums
    t_ref = int(et[0]) if n_events else 0  # exp aging: reference second of the factors, moved by a rebase
    n_aged = n_rebases = 0  # exp aging: positions with a factor so far (a prefix of the pool), and rebases done
    with np.errstate(over="ignore"):  # an overflow shows up as an infinite weight, which the batch loop turns into a ValueError
        base = float(np.float64(a) ** beta)
    parents, children, rels = [], [], []
    n_batches = n_bootstrap = n_capped = n_short = 0
    n_fallback = 0  # slots finished by the exact fallback after MAX_REDRAWS rounds (D-37)
    i = 0 if start_sec is None else int(np.searchsorted(et, start_sec, side="left"))  # the events before it are the history

    # the history enters with the weights a run of its own links would have left: the same two expressions as below
    w0[:i] = base if eta_ev is None else eta_ev[:i] * base
    held = np.flatnonzero(deg[:i])
    with np.errstate(over="ignore"):
        w0[held] = (deg[held] + a) ** beta if eta_ev is None else eta_ev[held] * (deg[held] + a) ** beta

    while i < n_events:
        n_el = int(np.searchsorted(et, et[i], side="left"))  # events strictly earlier than this one: the eligible pool
        if step == 0.0:
            j = i + 1
        else:
            top = n_dated if i < n_dated else n_events
            j = min(i + max(1, int(step * n_el)), top)
            j = int(np.searchsorted(et, et[j - 1], side="right"))  # never split a timestamp group
        w0[i:j] = base if eta_ev is None else eta_ev[i:j] * base  # entrants join with k = 0
        slots = i + np.flatnonzero(ek[i:j])
        if len(slots):
            boot = n_el == 0
            pool = first_roots if boot else n_el  # bootstrap: the roots that enter in the slots' own second
            slot_node = eng[slots]
            m_want = schedule.slot_m[slot_node - n_r]
            if uniform:
                c, n_pos = None, pool
            else:
                with np.errstate(over="ignore", invalid="ignore"):  # a non-finite weight is reported below as an overflow
                    if exp_aging:
                        if pool > n_aged:  # new candidates: factors once, after a rebase when the newest exponent would pass EXP_REBASE
                            if (et[pool - 1] - t_ref) / 86400.0 / aging[1] > load.EXP_REBASE:
                                t_ref, n_aged, n_rebases = int(et[pool - 1]), 0, n_rebases + 1
                            g_exp[n_aged:pool] = load._exp_aging_factors(et[n_aged:pool], t_ref, aging[1])
                            w_exp[n_aged:pool] = w0[n_aged:pool] * g_exp[n_aged:pool]
                            n_aged = pool
                        w = w_exp[:pool]
                    else:
                        w = w0[:pool]
                        if aging is not None:  # age in days at the batch's first second (undated batch: the last dated second)
                            w = w * load._aging_weights(aging, ((et[i] if i < n_dated else et[n_dated - 1]) - et[:pool]) / 86400.0)
                    c = np.cumsum(w)
                if not np.isfinite(c[-1]):
                    raise ValueError(f"attachment weights overflow (a={a}, beta={beta}): a weight or the cumulative total is not finite; lower beta or a")
                n_pos = int(np.count_nonzero(w))  # candidates with positive weight
            m_eff = np.minimum(m_want, n_pos)
            total = int(m_eff.sum())
            src = load._pick(rng.random(total), c, pool)
            slot_of = np.repeat(np.arange(len(slots)), m_eff)  # slot (within the batch) of every draw, in draw order
            multi = np.flatnonzero(m_eff[slot_of] > 1)  # draws of slots with several parents
            rounds = 0
            while len(multi):
                _, keep = np.unique(slot_of[multi] * pool + src[multi], return_index=True)  # first occurrence in draw order stays
                dup = np.ones(len(multi), bool)
                dup[keep] = False
                redo = multi[dup]
                if len(redo) == 0:
                    break
                rounds += 1
                if rounds > load.MAX_REDRAWS:
                    load._finish_distinct(src, redo, slot_of, None if uniform else w, pool, rng.random(len(redo)))
                    n_fallback += int(len(np.unique(slot_of[redo])))
                    break
                src[redo] = load._pick(rng.random(len(redo)), c, pool)
            who, cnt = np.unique(src, return_counts=True)
            deg[who] += cnt
            with np.errstate(over="ignore"):
                w0[who] = (deg[who] + a) ** beta if eta_ev is None else eta_ev[who] * (deg[who] + a) ** beta
            if exp_aging:
                with np.errstate(over="ignore", invalid="ignore"):  # an infinite base weight times a zero factor is nan: reported as an overflow
                    w_exp[who] = w0[who] * g_exp[who]
            child_of_draw, parent_of_draw = slot_node[slot_of], eng[src]
            low = np.full(len(slots), np.iinfo(np.int64).max)
            np.minimum.at(low, slot_of, depth[parent_of_draw])
            low[low == np.iinfo(np.int64).max] = -1  # a slot with no parent has depth 0
            depth[slot_node] = low + 1
            np.bitwise_or.at(mask, child_of_draw, mask[parent_of_draw])
            parents.append(parent_of_draw)
            children.append(child_of_draw)
            rels.append(schedule.slot_rel[load._ranges(offset[slot_node - n_r], m_eff)])
            n_capped += int((m_eff < m_want).sum())
            n_short += int((m_want - m_eff).sum())
            if boot:
                n_bootstrap += total
        n_batches += 1
        i = j
    empty = np.zeros(0, np.int64)
    parent = np.concatenate(parents) if parents else empty
    child = np.concatenate(children) if children else empty
    rel = np.concatenate(rels) if rels else np.zeros(0, np.int8)
    meta = {"source": "sim", "rule": rule_name, "a": a, "beta": beta, "eta": eta_meta, "aging": aging, "step": step, "seed": labels,
            "numpy": np.__version__,
            "schedule": schedule.meta, "n_batches": n_batches, "n_bootstrap_edges": n_bootstrap, "n_m_capped": n_capped,
            "n_edges_short": n_short, "n_fallback_slots": n_fallback, "n_aging_rebases": n_rebases,
            "n_undated_slots": int((schedule.slot_sec == load.NO_TIME).sum()),
            "n_never_entering_roots": int((schedule.root_sec == load.NO_TIME).sum()), "start_sec": start_sec}
    return load._sim_net(schedule, parent, child, rel, depth, mask, fam_names, meta, eta=eta_node)
