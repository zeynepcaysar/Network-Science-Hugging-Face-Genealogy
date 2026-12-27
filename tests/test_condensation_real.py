"""Checks of the committed condensation diagnostics (marked `data`; MODEL-06, D-01, D-04), plan 08-14.

rq2_growth/condensation.py is tested on a hand-made world in tests/test_condensation.py; this module reads what the real run committed (results/rq2/condensation.csv,
numbers_condensation.csv and condensation.md) as git blobs (`git show HEAD:results/rq2/<file>`, not the working tree, so a local rerun stays invisible until it is
committed). It checks that every row is there with its 100 networks, that the real shares of two families are counted again here from the links with numpy, that median
and band of k_max over N follow from the per-network values of ladder_networks.csv and the monthly ones from the replicate files, that the base models have real rows
only, and that the words of the note follow from the table. Nothing is judged about what the shares are: that is the result.

Run from the repo root after activating the venv:  python -m pytest tests/test_condensation_real.py -m data -q -rs
"""
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ("full", "no_swarm", "quant_collapsed")
FAMILIES = ("Llama", "Mistral", "Qwen", "Gemma")
GROUPS = ("pooled",) + FAMILIES
RUNGS = ("M0", "M1", "M1p", "M2", "M3", "joint", "gamma")
BASES = {"base:Llama-3.1-8B": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
         "base:Mistral-7B": ("mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2"),
         "base:Qwen2.5-7B": ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"),
         "base:Gemma-2-9B": ("google/gemma-2-9b", "google/gemma-2-9b-it")}
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)][:34]   # 2024-01 to 2026-10
COLUMNS = ["version", "group", "network", "reading", "top", "month", "share", "lo", "hi", "links", "n_networks", "provisional"]
N_NETWORKS = 100
SEEDS = {"pooled": 1001, "family": 1101}   # the first seed of the pooled and of the family networks


@lru_cache(maxsize=None)
def blob(name):
    """Text of results/rq2/<name> at HEAD (list-form arguments, no shell)."""
    out = subprocess.run(["git", "show", f"HEAD:results/rq2/{name}"], capture_output=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    return out.stdout.decode("utf-8")


@pytest.fixture(scope="module")
def table():
    got = pd.read_csv(StringIO(blob("condensation.csv")), dtype=str, keep_default_na=False)
    assert list(got.columns) == COLUMNS
    for column in ("share", "lo", "hi"):
        got[column] = pd.to_numeric(got[column].replace("", np.nan))
    for column in ("top", "links", "n_networks"):
        got[column] = got[column].astype(np.int64)
    return got


@pytest.fixture(scope="module")
def cells(table):
    """{(version, group, network, reading, top): rows in month order}."""
    return {key: part for key, part in table.groupby(["version", "group", "network", "reading", "top"], sort=False)}


@pytest.fixture(scope="module")
def numbers():
    got = pd.read_csv(StringIO(blob("numbers_condensation.csv")), dtype=str, keep_default_na=False)
    return dict(zip(zip(got["version"], got["family"], got["series"], got["name"]), got["value"]))


# ---------------------------------------------------------------- the rows
def test_rows_complete(table, cells, numbers):
    """Three versions, pooled and four families, the real network and seven rungs, 34 months, two readings, two tops; 100 networks wherever there is a link; nothing provisional."""
    want = [(v, g, n, r, t) for v in VERSIONS for g in GROUPS + tuple(BASES) for n in (("real",) if g in BASES else ("real",) + RUNGS)
            for r, t in (("month", 1), ("month", 10), ("so_far", 1), ("so_far", 10), ("kmax_over_n", 1))]
    assert list(cells) == want and set(table["provisional"]) == {"False"} and numbers[("", "", "", "provisional")] == "False"
    for (version, group, network, reading, top), part in cells.items():
        assert part["month"].tolist() == ([""] if reading == "kmax_over_n" else MONTHS)
        there = part["links"].to_numpy() > 0
        assert (part["share"].notna().to_numpy() == there).all(), (version, group, network, reading, top)   # a month without links is empty, never 0
        assert ((part["share"][there] > 0) & (part["share"][there] <= 1)).all()
        if network == "real":
            assert part["lo"].isna().all() and part["hi"].isna().all() and (part["n_networks"] == 0).all()
        else:
            assert part["n_networks"].tolist() == [N_NETWORKS if t else 0 for t in there]
            assert (part["lo"][there] <= part["share"][there]).all() and (part["share"][there] <= part["hi"][there]).all()
            assert part["links"].tolist() == cells[(version, group, "real", reading, top)]["links"].tolist()
    for (version, group, network, reading, top), part in cells.items():
        if top == 1 and reading != "kmax_over_n":
            ten = cells[(version, group, network, reading, 10)]
            there = part["links"].to_numpy() > 0
            assert (part["share"].to_numpy()[there] <= ten["share"].to_numpy()[there] + 1e-12).all()


# ---------------------------------------------------------------- the real network, counted again
def top_share(parents, top):
    """The share of a list of links (their parents) that goes to the `top` parents with most of them; NaN without a link."""
    if not len(parents):
        return np.nan
    counts = np.sort(np.unique(parents, return_counts=True)[1])[::-1]
    return counts[:top].sum() / len(parents)


def series_again(parent, month_text, reading, top):
    """The 34 shares and link counts of one reading, from the parent and the month of every link."""
    chosen = [parent[(month_text == m) if reading == "month" else (month_text <= m)] for m in MONTHS]
    return np.array([top_share(c, top) for c in chosen], float), [len(c) for c in chosen]


def links_of(net):
    """(parent, month as text) of every dated link of a Net, from its arrays."""
    import load
    dated = net.t != load.NO_TIME
    return net.parent[dated], net.t[dated].astype("datetime64[s]").astype("datetime64[M]").astype(str)


@pytest.mark.parametrize("version", VERSIONS)
def test_real_series_recomputed(cells, numbers, version):
    """Both shares of Qwen and Gemma, every month, and k_max over N equal the values counted here from the links of the family's own network."""
    import load
    for family in ("Qwen", "Gemma"):
        net = load.load_net(version, families=(family,))
        parent, month = links_of(net)
        for reading in ("month", "so_far"):
            for top in (1, 10):
                share, links = series_again(parent, month, reading, top)
                rows = cells[(version, family, "real", reading, top)]
                np.testing.assert_allclose(rows["share"].to_numpy(), share, rtol=1e-7, equal_nan=True)
                assert rows["links"].tolist() == links
                if reading == "month":
                    assert int(numbers[(version, family, "real", "months_without_links")]) == links.count(0)
        row = cells[(version, family, "real", "kmax_over_n", 1)].iloc[0]
        assert row["share"] == pytest.approx(np.unique(net.parent, return_counts=True)[1].max() / net.n_nodes, rel=1e-7) and row["links"] == net.n_edges


# ---------------------------------------------------------------- the rungs
def test_kmax_matches_networks(cells):
    """Median and 95% band of k_max over N of every rung, group and version equal those of the per-network values in ladder_networks.csv (plan 08-07)."""
    networks = pd.read_csv(StringIO(blob("ladder_networks.csv")), dtype=str, keep_default_na=False)
    networks = networks[networks["rung"].isin(RUNGS)]   # the optional rung of plan 08-18 is not read by condensation.py
    networks["kmax_over_n"] = networks["kmax_over_n"].astype(float)
    found = networks.groupby(["version", "group", "rung"])["kmax_over_n"]
    assert len(found) == len(VERSIONS) * len(GROUPS) * len(RUNGS)
    for (version, group, rung), values in found:
        assert len(values) == N_NETWORKS
        row = cells[(version, group, rung, "kmax_over_n", 1)].iloc[0]
        lo, hi = np.percentile(values, [2.5, 97.5])
        assert (row["share"], row["lo"], row["hi"]) == (pytest.approx(np.median(values), rel=1e-6), pytest.approx(lo, rel=1e-6), pytest.approx(hi, rel=1e-6)), (version, group, rung)


def test_bands_recomputed_from_the_replicate_files(cells):
    """When the replicate files are in data/.cache/ladder, the monthly medians and bands of no_swarm are recomputed from them with np.load only, and their links are the real ones."""
    import load
    folder, checked = load.DATA / ".cache" / "ladder", 0
    for group in ("pooled", "Gemma"):
        first = SEEDS["pooled" if group == "pooled" else "family"]
        for rung in ("M1", "M2", "M3", "joint"):
            files = [folder / f"rep_ladder_no_swarm_{group}_{rung}_{seed}.npz" for seed in range(first, first + N_NETWORKS)]
            if not all(f.is_file() for f in files):
                continue
            shares = {(reading, top): [] for reading in ("month", "so_far") for top in (1, 10)}
            real_links = cells[("no_swarm", group, "real", "month", 1)]["links"].tolist()
            for f in files:
                with np.load(f, allow_pickle=False) as found:
                    links = found["links"].astype(float)
                    assert links.tolist() == real_links, f.name   # the arrivals of the real network, month by month
                    for top in (1, 10):
                        shares[("month", top)].append(np.divide(found[f"top{top}_new"], links, out=np.full(len(links), np.nan), where=links > 0))
                        shares[("so_far", top)].append(found[f"top{top}_so_far"])
            for (reading, top), matrix in shares.items():
                rows, matrix = cells[("no_swarm", group, rung, reading, top)], np.array(matrix)
                there = rows["links"].to_numpy() > 0
                lo, hi = np.percentile(matrix[:, there], [2.5, 97.5], axis=0)
                for column, wanted in (("share", np.median(matrix[:, there], axis=0)), ("lo", lo), ("hi", hi)):
                    np.testing.assert_allclose(rows[column].to_numpy()[there], wanted, rtol=1e-7)
            checked += 1
    if not checked:
        pytest.skip("no complete set of replicate files in data/.cache/ladder")
    assert checked == 8


# ---------------------------------------------------------------- the matched base models
def below(net, seeds):
    """Bool per node: the seeds and every model below them, by a search over the links."""
    inside = np.isin(net.ids, list(seeds))
    assert inside.sum() == len(seeds)
    while True:
        reached = inside.copy()
        reached[net.child[inside[net.parent]]] = True
        if (reached == inside).all():
            return inside
        inside = reached


def test_bases(cells, numbers):
    """Four base models on every version with real rows only, counted again here from the links inside their subtrees; the note reads n/a for the rungs, with the reason."""
    import load
    assert not [key for key in cells if key[1].startswith("base:") and key[2] != "real"]
    for version in VERSIONS:
        net = load.load_net(version, families=FAMILIES)
        _, month = links_of(net)
        assert len(month) == net.n_edges   # every link is dated, so the masks below fit
        for group, seeds in BASES.items():
            inside = below(net, seeds)
            kept = inside[net.parent] & inside[net.child]
            for reading, top in (("month", 1), ("month", 10), ("so_far", 1), ("so_far", 10)):
                share, links = series_again(net.parent[kept], month[kept], reading, top)
                rows = cells[(version, group, "real", reading, top)]
                np.testing.assert_allclose(rows["share"].to_numpy(), share, rtol=1e-7, equal_nan=True)
                assert rows["links"].tolist() == links
            row = cells[(version, group, "real", "kmax_over_n", 1)].iloc[0]
            assert row["share"] == pytest.approx(np.unique(net.parent[kept], return_counts=True)[1].max() / inside.sum(), rel=1e-7)
            assert numbers[(version, group, "real", "models")] == str(int(inside.sum()))
    section = blob("condensation.md").split("## The matched base models")[1].split("\n## ")[0]
    rows = [line for line in section.split("\n") if line.startswith("| ") and "base model" not in line]
    assert len(rows) == len(VERSIONS) * len(BASES) and all(line.endswith("| n/a |") for line in rows)
    assert "a simulated network has no matched-base subtrees" in section


# ---------------------------------------------------------------- the note
def test_note_follows_the_table(cells, numbers):
    """The 12-month means, the word of every series and the place of the real value follow from the table; the first paragraph holds them; declaration, definitions and limits stand."""
    from rq2lib import heldout
    text = blob("condensation.md")
    first = text.split("\n\n")[0].split("\n")
    labels = {"pooled": "the four families pooled", **{f: f for f in FAMILIES}}
    for version in VERSIONS:
        for group in GROUPS:
            line = [l for l in first if l.startswith(f"On {version}, {labels[group]}:")]
            assert len(line) == 1, (version, group)
            for reading, top in (("month", 1), ("month", 10), ("so_far", 1), ("so_far", 10)):
                share, name = cells[(version, group, "real", reading, top)]["share"].to_numpy(), f"{reading}_top{top}"
                start, end = np.nanmean(share[:12]), np.nanmean(share[-12:])
                assert float(numbers[(version, group, "real", f"{name}_first12")]) == pytest.approx(start, rel=1e-6)
                assert float(numbers[(version, group, "real", f"{name}_last12")]) == pytest.approx(end, rel=1e-6)
                if abs(abs(end - start) - 0.05) > 1e-6:   # the word is formed before the shares are rounded to 8 digits
                    word = "stays level" if abs(end - start) < 0.05 else "rises" if end > start else "falls"
                    assert numbers[(version, group, "real", f"{name}_word")] == word
                if reading == "month":
                    assert all(format(x, ".3g") in line[0] for x in (float(numbers[(version, group, "real", f"{name}_{part}")]) for part in ("first12", "last12")))
                    assert numbers[(version, group, "real", f"{name}_word")] in line[0]
                for rung in RUNGS:
                    lo, hi = (float(numbers[(version, group, rung, f"{name}_last12_{edge}")]) for edge in ("lo", "hi"))
                    where = numbers[(version, group, rung, f"{name}_last12_real")]
                    if min(abs(end - lo), abs(end - hi)) > 1e-6:
                        assert where == ("above" if end > hi else "below" if end < lo else "inside"), (version, group, rung, name)
                    if reading == "month":
                        months = [int(numbers[(version, group, rung, f"{name}_months_{w}")]) for w in ("above", "inside", "below")]
                        assert sum(months) == int(np.isfinite(share).sum())
    assert heldout.HELD_OUT_DECLARATION in text and "No network is called condensed here" in text and "adds no vote" in text
    assert "most new children in that month" in text and "with most children by then hold" in text and "own network" in text
    for word in ("winner", "best model", "causes", "caused by", "proves"):
        assert word not in text.lower()
