"""The statistics that a rung is scored on, read on a real or a simulated network by one code path (MODEL-03; D-06, D-08).

Plan 08-01 reads two of the five counted statistics: the share of models without a child (leaf share) and the share of all links that the
ten models with most children hold (top-10 edge share). Both are the definitions of rq2lib.sim_stats, which the simulator's convergence
check uses, so the values on the real network and on a simulated one are computed by the same functions.

STATS_VERSION goes into the stamp of every replicate file (rq2lib.ladder_runs): when a definition here changes, the version changes and
the files written under the old one count as missing. This module is not imported by rq2lib.ladder (a rung cannot see a score).

    values = validation.statistics(net)       # {"leaf_share": ..., "top10_share": ...}, keys in STATISTICS order
"""
from rq2lib import sim_stats

STATS_VERSION = "1"                    # raise it when a definition below changes
STATISTICS = ("leaf_share", "top10_share")
TOP_N = 10                             # top10_share: the ten largest out-degrees over the edge count


def leaf_share(net):
    """Share of the nodes of a Net that have no child (sim_stats.leaf_share)."""
    return sim_stats.leaf_share(net)


def top_share(net):
    """Share of the links that the ten nodes with most children hold (sim_stats.top_share with TOP_N)."""
    return sim_stats.top_share(net, TOP_N)


def statistics(net):
    """{"leaf_share", "top10_share"} of a Net, keys in STATISTICS order."""
    return {"leaf_share": leaf_share(net), "top10_share": top_share(net)}
