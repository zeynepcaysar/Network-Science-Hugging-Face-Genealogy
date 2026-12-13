"""The held-out guard of Phase 7 (D-15): which Phase 8 validation targets were seen, and the three layers that keep them unseen.

Phase 8 validates the growth-model ladder against statistics of the real network that no parameter may have been chosen from:
the top-20 overlap of the monthly hub lists (hub turnover) and the top-10 edge share, among others (MODEL-03). While Phase 7 was
discussed, the top-1 and top-10 shares of the real network and of four networks grown with aging were printed by accident
(HELD_OUT_DECLARATION). They were not used for a decision. To keep it that way, no Phase 7 stage computes such a statistic for a
network with aging: turnover and young share are compared with the aging-free networks of D-04 and D-09 only, and the beta of
an aging candidate is the only thing reported about it.

Three layers (T-07-03), each with a test in tests/test_aging_guard.py:

    refuse_aging(net)       runtime: every function of rq2lib.turnover starts with it and raises ValueError for a Net whose
                            meta["aging"] is not None (every network grown by load.simulate carries that key)
    GUARDED                 imports: no module of the list imports a name of FORBIDDEN_IMPORTS (an AST walk; a module that is not
                            written yet is skipped by the test)
    FORBIDDEN_NAMES         outputs: no name of a numbers file of an aging stage contains one of these substrings

    from rq2lib import heldout
    heldout.refuse_aging(net)                                   # first line of a function that reads a held-out statistic
    assert not any(part in name.lower() for part in heldout.FORBIDDEN_NAMES)
"""

HELD_OUT = ("top-20 overlap", "top-10 share", "top-1 share", "young share", "k_max over N")  # the statistics of Phase 8 (MODEL-03, MODEL-06) that Phase 7 does not read on a network with aging
HELD_OUT_DECLARATION = (  # D-15; quoted word for word in the notes of the hub, first-mover and aging stages
    "Held-out data already seen: while this phase was discussed on 10 Dec 2026 the top-1 and top-10 shares of the real network "
    "and of four aging networks (beta 1 with lognormal sigma 0.5 and 0.75; beta 1.15 and 1.26 without fitness) were printed by "
    "accident. They were not used for a decision, and Phase 8 declares the same. No stage of this phase computes the top-20 "
    "overlap, the top-10 share or the young share for a network grown with aging: turnover and young share are compared with "
    "the aging-free networks of D-04 and D-09 only, and no parameter is chosen from them.")
FORBIDDEN_NAMES = ("top1", "top10", "top20", "turnover", "young_share", "kmax")  # substrings no numbers file of an aging stage may hold
FORBIDDEN_IMPORTS = ("turnover", "sim_stats", "hubs", "first_movers")  # names a guarded module must not import
GUARDED = (  # repo-relative paths of the modules that hold or read networks grown with aging
    "rq2_growth/rq2lib/aging_sim.py", "rq2_growth/rq2lib/aging_fitness.py", "rq2_growth/rq2lib/aging_verdict.py",
    "rq2_growth/aging.py", "rq2_growth/aging_spread.py", "rq2_growth/aging_rule.py", "rq2_growth/aging_beta.py",
    "rq2_growth/aging_recovery.py", "rq2_growth/aging_checks.py", "rq2_growth/rq2lib/agebias.py")


def refuse_aging(net):
    """Raise ValueError naming D-15 when net was grown with aging (meta["aging"] is not None); a loaded network has no such key."""
    spec = net.meta.get("aging")
    if spec is not None:
        raise ValueError(f"D-15: this network was grown with aging {spec!r}; turnover, top shares and young share are held out for "
                         "Phase 8 and are read on aging-free networks only")
