"""The degree shape of D-09 written out again from replicate files, for the data tests of the ladder, the forecast and the family hold-out (08-REVIEW WR-09).

It reads the histograms with np.load and uses nothing of rq2lib, so a wrong histogram, median curve or limit in the scored tables cannot repeat itself here. The curves
P(K >= x | K >= 1) are step functions that change only at a child count that occurs, so the largest gap over every whole x is the largest gap over those counts.
"""
import numpy as np
import pytest


def shares(k, n, at):
    """P(K >= x | K >= 1) for every x of `at`, from the child counts k >= 1 that occur and the number of models with each."""
    k, n = np.asarray(k, np.int64), np.asarray(n, np.float64)
    k, n = k[k >= 1], n[k >= 1]
    order = np.argsort(k)
    k, n = k[order], n[order]
    above = np.append(np.cumsum(n[::-1])[::-1], 0.0)
    return above[np.searchsorted(k, at, side="left")] / n.sum()


def recomputed(folder, block, version, group, rung, seeds, real_children):
    """(distance of the real network, median and 95th percentile of the distances of the simulated networks, share of models at the largest gap: real minus median).

    real_children holds one child count per model. Each simulated curve is compared with the median of the others, the real one with the median of all.
    The test is skipped when the replicate files (git-ignored) are not on this machine.
    """
    names = [folder / ".cache" / "ladder" / f"rep_{block}_{version}_{group}_{rung}_{seed}.npz" for seed in seeds]
    if not all(name.is_file() for name in names):
        pytest.skip(f"no replicate files of {block} {version} {group} {rung} in data/.cache/ladder")
    hists = []
    for name in names:
        with np.load(name, allow_pickle=False) as found:
            hists.append((found["hist_k"], found["hist_n"]))
    real_k, real_n = np.unique(np.asarray(real_children), return_counts=True)
    at = np.unique(np.concatenate([real_k] + [k for k, _ in hists]))
    at = at[at >= 1]
    curves = np.array([shares(k, n, at) for k, n in hists])
    own = [np.abs(curves[i] - np.median(np.delete(curves, i, axis=0), axis=0)).max() for i in range(len(curves))]
    gap = shares(real_k, real_n, at) - np.median(curves, axis=0)
    return float(np.abs(gap).max()), float(np.median(own)), float(np.percentile(own, 95)), float(gap[np.argmax(np.abs(gap))])


def check(row, got):
    """The row of a scored table (text cells) against recomputed(): distance, median, limit, fail and which tail is heavier."""
    real, median, limit, gap = got
    assert (float(row["real"]), float(row["median"]), float(row["hi"])) == pytest.approx((real, median, limit), rel=1e-7), (row["version"], row["group"], row["rung"])
    assert row["fails"] == str(real > limit) and row["direction"] == ("real tail heavier" if gap > 0 else "real tail lighter")
