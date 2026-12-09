"""Freeze the four FIT-05 grouping variables once, before any fitness number on the real data exists (D-10, D-11, U-1).

Review (writes nothing):  python rq2_growth/freeze_groups.py --review [--line-scheme two|three] [--licence-scheme literal|wide]
Freeze (once):            python rq2_growth/freeze_groups.py [--line-scheme two|three] [--licence-scheme literal|wide]
Re-verify at any time:    python rq2_growth/freeze_groups.py --check
Other options: --out DIR (default rq2_growth/external), --official CSV (the frozen official list), --size PARQUET (the frozen size table).

Input:  data/models.jsonl, the model records, read by this script only (the D-11 exception to reading v1 through load.py; no
        analysis stage reads it). Its md5 is checked against data/MANIFEST.txt before a line is parsed, every line goes through
        json.loads so ids such as None and NA stay strings, and malformed lines are counted and skipped. The nodes and edges of the
        full network come from load.load_tables("full"); the official list and the size table are read through their
        md5-checked readers (rq2lib.official, rq2lib.outside).
Output: groups.parquet (one row per node of nodes.csv, columns rq2lib.groupsfreeze.GROUP_COLUMNS) and groups.provenance.json (the
        md5 of the parquet and of every input, the line scheme and the licence scheme, thresholds, rule texts and counts), written
        through outside.write_frozen. --review prints the group sizes, the licence departure line, LINE_RULE, the merge counts with
        examples and all official nodes with their name-rule labels, so the user can review them before the freeze.
The script refuses to overwrite an existing table or sidecar: a different definition is a separate secondary table, never a
replacement. --check verifies the parquet md5, re-derives the table with the schemes stored in the sidecar and compares every
column, and compares the md5 of every input with the sidecar.
Exit codes: 0 done or all checks passed; 1 error, refusal or mismatch.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import groupsfreeze as gf  # noqa: E402
from rq2lib import official, outside  # noqa: E402

MODELS = "models.jsonl"
MANIFEST_LINE = re.compile(r"^([0-9a-f]{32})\s+([\d,]+) rows\s+(\S+)\s*$")
INPUT_KEYS = ("models_jsonl_md5", "manifest_md5", "nodes_csv_md5", "edges_csv_md5", "official_csv_md5", "size_parquet_md5")


class FreezeError(Exception):
    """A refusal with a reason the user can act on; main prints it and exits 1."""


# ---------------------------------------------------------------- inputs
def manifest_md5(data_dir, name):
    """The md5 that data/MANIFEST.txt lists for data/<name>, or None when the manifest has no such line."""
    manifest = Path(data_dir) / "MANIFEST.txt"
    if not manifest.is_file():
        raise FreezeError(f"{manifest} not found - the md5 of {name} cannot be checked (see data/README.md)")
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        m = MANIFEST_LINE.match(line)
        if m and m.group(3) == f"data/{name}":
            return m.group(1)
    return None


def check_models(data_dir):
    """The path of the model records after its md5 matched data/MANIFEST.txt; FreezeError when missing, unlisted or changed."""
    path = Path(data_dir) / MODELS
    if not path.is_file():
        raise FreezeError(f"{path} not found - the licence tags come from this frozen file (see data/README.md)")
    want = manifest_md5(data_dir, MODELS)
    if want is None:
        raise FreezeError(f"data/MANIFEST.txt has no line for data/{MODELS} - its md5 cannot be checked, nothing is parsed")
    got = official.file_md5(path)
    if got != want:
        raise FreezeError(f"{path} md5 {got} does not match the MANIFEST.txt md5 {want} - the frozen file was changed, nothing is parsed")
    return path


def read_licences(path):
    """(licences, n_lines, n_rejected, n_multi_licence): {id: first license tag or ''} from the records, one json.loads per line.

    A line that is not valid JSON, is not an object or has no string id is counted in n_rejected and skipped; blank lines are not
    counted. The first record of a repeated id wins. n_multi_licence counts records with more than one license tag.
    """
    licences, n_lines, n_rejected, n_multi = {}, 0, 0, 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                n_rejected += 1
                continue
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                n_rejected += 1
                continue
            tags = record.get("tags")
            found = [t[len("license:"):] for t in tags if isinstance(t, str) and t.startswith("license:")] if isinstance(tags, list) else []
            n_multi += len(found) > 1
            licences.setdefault(record["id"], found[0] if found else "")
    return licences, n_lines, n_rejected, n_multi


def input_md5s(args):
    """The md5 of every input the table is derived from, keyed as in the sidecar."""
    data = load.DATA
    return {"models_jsonl_md5": official.file_md5(data / MODELS) if (data / MODELS).is_file() else "missing",
            "manifest_md5": official.file_md5(data / "MANIFEST.txt"), "nodes_csv_md5": official.file_md5(data / "nodes.csv"),
            "edges_csv_md5": official.file_md5(data / "edges.csv"), "official_csv_md5": official.file_md5(args.official),
            "size_parquet_md5": official.file_md5(args.size)}


def read_inputs(args):
    """Everything the rules need, from the frozen files; FreezeError when an input is missing, changed or foreign."""
    path = check_models(load.DATA)
    licences, n_lines, n_rejected, n_multi = read_licences(path)
    try:
        official_df, _ = official.read_official(args.official)
        size_frame, _ = outside.read_size_table(args.size)
    except (FileNotFoundError, ValueError) as e:
        raise FreezeError(str(e)) from e
    bad = [text for ok, text in official.check_inputs(args.official) if not ok]
    if bad:
        raise FreezeError("the official list does not belong to the data in use: " + "; ".join(bad))
    nodes, edges = load.load_tables("full")
    read = {"n_lines": n_lines, "n_rejected": n_rejected, "n_multi_licence": n_multi, "n_records": len(licences),
            "n_duplicate_ids": n_lines - n_rejected - len(licences)}
    return {"nodes": nodes, "edges": edges, "licences": licences, "official": official_df, "size": size_frame, "read": read}


# ---------------------------------------------------------------- the table
def thresholds():
    return {"BULK_MIN": gf.BULK_MIN, "QUANT_SHARE_MIN": gf.QUANT_SHARE_MIN, "SIZE_EDGES": list(gf.SIZE_EDGES),
            "INSTRUCT_TOKENS": list(gf.INSTRUCT_TOKENS), "BASE_TOKENS": list(gf.BASE_TOKENS), "OTHER_TOKENS": list(gf.OTHER_TOKENS),
            "POST_TRAINED_TOKENS": list(gf.POST_TRAINED_TOKENS), "QWEN3_RELEASE": gf.QWEN3_RELEASE.pattern,
            "WIDE_PERMISSIVE": list(gf.WIDE_PERMISSIVE), "DEPARTURE_STRINGS": list(gf.DEPARTURE_STRINGS)}


def derive(args, ctx, line_scheme, licence_scheme):
    return gf.build_groups(ctx["nodes"], ctx["edges"], ctx["licences"], ctx["official"], ctx["size"], line_scheme, licence_scheme)


def provenance(args, ctx, counts, line_scheme, licence_scheme):
    prov = {"freeze_date": datetime.now(timezone.utc).date().isoformat(), "script": "rq2_growth/freeze_groups.py",
            "loader": 'load.load_tables("full")', "line_scheme": line_scheme, "licence_scheme": licence_scheme,
            "thresholds": thresholds(), "LINE_RULE": gf.line_rule(line_scheme), "LICENCE_RULE": gf.licence_rule(licence_scheme),
            "UPLOADER_RULE": gf.UPLOADER_RULE, "SIZE_RULE": gf.SIZE_RULE, "counts": counts, "read": ctx["read"],
            "note": "Derived once from the frozen v1 files before any fitness number on the real data (D-10, D-11); the model "
                    "records are read by freeze_groups.py only. A different definition is a labelled secondary table, never a "
                    "replacement of this one."}
    prov.update(input_md5s(args))
    return prov


def freeze(args):
    parquet = args.out / "groups.parquet"
    if parquet.exists() or outside.sidecar_path(parquet).exists():
        print(f"refusing to overwrite {parquet} - the group table is frozen (D-10, D-11); a variant is a separate labelled "
              "secondary table, never a replacement", file=sys.stderr)
        return 1
    ctx = read_inputs(args)
    frame, counts = derive(args, ctx, args.line_scheme, args.licence_scheme)
    prov = provenance(args, ctx, counts, args.line_scheme, args.licence_scheme)
    md5 = outside.write_frozen(frame, parquet, prov)
    print(f"line scheme {args.line_scheme}, licence scheme {args.licence_scheme}, {len(frame):,} nodes")
    for group in ("licence_class", "uploader_type", "line", "size_class"):
        print(f"{group}: " + ", ".join(f"{k} {v:,}" for k, v in counts[group].items()))
    print(f"md5 {md5}")
    print(f"wrote {parquet}")
    print(f"wrote {outside.sidecar_path(parquet)}")
    return 0


def check(args):
    parquet = args.out / "groups.parquet"
    passed = True

    def report(ok, text):
        nonlocal passed
        passed = passed and ok
        print(f"{'PASS' if ok else 'FAIL'}  {text}")

    try:
        stored, md5 = outside.read_frozen(parquet, gf.GROUP_COLUMNS)
        prov = outside.load_provenance(parquet)
    except (FileNotFoundError, ValueError) as e:
        report(False, str(e))
        print("SOME CHECKS FAILED")
        return 1
    report(True, f"md5 of {parquet.name} matches parquet_md5 in its sidecar ({md5})")
    line_scheme, licence_scheme = prov["line_scheme"], prov["licence_scheme"]
    report(prov["LINE_RULE"] == gf.line_rule(line_scheme), f"LINE_RULE in the sidecar is the rule text of line scheme {line_scheme}")
    report(prov["LICENCE_RULE"] == gf.licence_rule(licence_scheme),
           f"LICENCE_RULE in the sidecar is the rule text of licence scheme {licence_scheme}")
    now = input_md5s(args)
    for key in INPUT_KEYS:
        report(now[key] == prov.get(key), f"{key} {'equals' if now[key] == prov.get(key) else 'is ' + now[key] + ', the table was frozen from'} {prov.get(key)}")
    try:
        ctx = read_inputs(args)
    except FreezeError as e:
        report(False, f"cannot re-derive the table: {e}")
    else:
        fresh, counts = derive(args, ctx, line_scheme, licence_scheme)
        report(len(fresh) == len(stored), f"{len(stored):,} rows in the table, {len(fresh):,} re-derived")
        for col in gf.GROUP_COLUMNS:
            same = len(fresh) == len(stored) and fresh[col].astype(object).reset_index(drop=True).equals(
                stored[col].astype(object).reset_index(drop=True))
            report(same, f"column {col} equals the re-derived column")
        report(json.loads(json.dumps(counts, sort_keys=True)) == prov["counts"], "the counts equal the re-derived counts")
    print("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED")
    return 0 if passed else 1


# ---------------------------------------------------------------- review
def top(series, n):
    return ", ".join(f"{k} {v:,}" for k, v in series.value_counts().head(n).items())


def example_rows(ids, detail, mask, n, extra=""):
    """Up to n evenly spread example lines of the nodes in mask, with the distance to each seed class and the parents' lines."""
    where = np.flatnonzero(mask)
    if not len(where):
        return ["    (none)"]
    pick = where[np.unique(np.linspace(0, len(where) - 1, min(n, len(where))).astype(int))]
    lines = []
    for i in pick:
        dist = "  ".join(f"d_{cls}={'-' if not np.isfinite(detail['d'][k][i]) else int(detail['d'][k][i])}"
                         for k, cls in enumerate(gf.LINE_SEED_CLASSES))
        lines.append(f"    {ids[i]}  line={gf.LINE_CLASSES[detail['code'][i]]}  line_distance={int(detail['dist'][i])}  {dist}{extra}")
    return lines


def print_line_counts(scheme, counts):
    print(f"-- line scheme {scheme}: classes " + ", ".join(f"{c} {counts[c]:,}" for c in gf.LINE_CLASSES)
          + "; seeds " + ", ".join(f"{c} {n:,}" for c, n in counts["seeds"].items()))
    print(f"   n_merge {counts['n_merge']:,} (by rel {counts['n_merge_by_rel']:,}, by parents {counts['n_merge_by_parents']:,})")
    for key in ("n_mixed_merge", "n_merge_one_line", "n_merge_unknown", "n_mixed_merge_same_parent_line", "n_mixed_tie", "n_below_mixed"):
        print(f"   {key} {counts[key]:,}")
    q = counts["distance_quartiles"]
    print("   distance quartiles (reached non-seed nodes): " + ", ".join(f"{k} {v:g}" for k, v in q.items()))


def review(args):
    ctx = read_inputs(args)
    nodes, edges = ctx["nodes"], ctx["edges"]
    frame, counts = derive(args, ctx, args.line_scheme, args.licence_scheme)
    ids = frame["id"].to_numpy(object)
    read = ctx["read"]
    print("== inputs (full network, frozen v1) ==")
    print(f"{len(nodes):,} nodes, {len(edges):,} edges; model records: {read['n_lines']:,} lines, {read['n_records']:,} records, "
          f"{read['n_rejected']:,} rejected, {read['n_duplicate_ids']:,} repeated ids (first kept), {read['n_multi_licence']:,} with more than one license tag")
    print(f"line scheme {args.line_scheme}, licence scheme {args.licence_scheme}")

    print("\n== licence ==")
    print(gf.licence_rule(args.licence_scheme))
    for cls in gf.LICENCE_CLASSES:
        sub = frame[frame["licence_class"] == cls]
        print(f"{cls}: {len(sub):,} nodes")
        if cls == "none":
            print("    " + ", ".join(f"{s} {int((sub['licence_source'] == s).sum()):,}" for s in ("no_tag", "no_record")))
        else:
            print("    top raw tags: " + top(sub["licence_raw"], 15))
    other = "wide" if args.licence_scheme == "literal" else "literal"
    other_frame, _ = gf.build_groups(nodes, edges, ctx["licences"], ctx["official"], ctx["size"], args.line_scheme, other)
    print(f"under licence scheme {other}: " + ", ".join(f"{c} {int((other_frame['licence_class'] == c).sum()):,}" for c in gf.LICENCE_CLASSES))
    parts = []
    for prefix, row in counts["licence_departure"].items():
        parts.append(f"{prefix}*: {row['n_nodes']:,} nodes, {row['literal']} (literal), {row['wide']} (wide)")
    print("Licence departure (literal vs wide): " + "; ".join(parts))

    print("\n== uploader type ==")
    print(gf.UPLOADER_RULE)
    for kind in gf.UPLOADER_TYPES:
        sub = frame[frame["uploader_type"] == kind]
        print(f"{kind}: {len(sub):,} nodes, {sub['uploader'].nunique():,} authors")
        print("    largest authors: " + top(sub["uploader"], 10))

    print("\n== base / instruct line ==")
    print("LINE_RULE (scheme " + args.line_scheme + "): " + gf.line_rule(args.line_scheme))
    other_scheme = "three" if args.line_scheme == "two" else "two"
    print_line_counts(args.line_scheme, counts["lines"])
    n_nodes, p, c, merge, label = gf.line_inputs(nodes, edges, ctx["official"], other_scheme)
    _, _, other_counts = gf.nearest_lines(n_nodes, p, c, merge, label)
    print_line_counts(other_scheme, other_counts)
    n_nodes, p, c, merge, label = gf.line_inputs(nodes, edges, ctx["official"], args.line_scheme)
    detail = gf.line_detail(n_nodes, p, c, merge, label)
    gf.line_counts(detail)
    print(f"examples under scheme {args.line_scheme} (distance to the nearest official seed of each class; - means none above):")
    finite = np.isfinite(detail["d"])
    different = detail["mixed_merge"] & (np.where(finite, detail["d"], -1).max(axis=0) != np.where(finite, detail["d"], 1e18).min(axis=0))
    print("  mixed merges at different distances:")
    print("\n".join(example_rows(ids, detail, different, 10)))
    print("  mixed merges whose parents all carry one line:")
    print("\n".join(example_rows(ids, detail, detail["same_parent_line"], 10)))
    print("  non-merge ties:")
    print("\n".join(example_rows(ids, detail, detail["tie"], 10)))
    print("  non-merge nodes below a mixed merge:")
    print("\n".join(example_rows(ids, detail, detail["below_mixed"], 10)))

    print("\n== size class ==")
    print(gf.SIZE_RULE)
    print("size_class: " + ", ".join(f"{k} {v:,}" for k, v in counts["size_class"].items()))
    print("size_class_active: " + ", ".join(f"{k} {v:,}" for k, v in counts["size_class_active"].items()))
    moved = frame[frame["size_class"] != frame["size_class_active"]]
    print(f"MoE reclass: {int(frame['is_moe'].fillna(False).sum()):,} MoE nodes, {len(moved):,} change class when reclassed by params_active")
    print("    " + top(moved["size_class"] + " -> " + moved["size_class_active"], 12))

    print("\n== official nodes (name-rule label under scheme two and scheme three) ==")
    rows = official_rows(ctx["official"], nodes)
    changed = [r for r in rows if r[2] != r[4]]
    print(f"{len(rows):,} official nodes; instruct/base/other under two: " + ", ".join(
        f"{c} {sum(1 for r in rows if r[2] == c):,}" for c in ("instruct", "base")) + "; under three: " + ", ".join(
        f"{c} {sum(1 for r in rows if r[4] == c):,}" for c in ("instruct", "base", "other")))
    print(f"{len(changed):,} official nodes change label under scheme three (marked *): " + top(
        pd.Series([f"{r[2]} -> {r[4]}" for r in changed]), 6))
    print("id | families | scheme two (matched token) | scheme three (matched token)")
    for node_id, families, two, tok2, three, tok3 in rows:
        print(f"{'*' if two != three else ' '} {node_id} | {families} | {two} ({tok2 or '-'}) | {three} ({tok3 or '-'})")
    return 0


def official_rows(official_df, nodes):
    """One row per official node: (id, families, class two, token two, class three, token three), sorted by id."""
    ids = sorted(set(official_df.loc[official_df["official"], "id"]))
    families = dict(zip(nodes["id"], nodes["families"]))
    rows = []
    for node_id in ids:
        two, tok2 = gf.name_match(node_id, "two")
        three, tok3 = gf.name_match(node_id, "three")
        rows.append((node_id, families.get(node_id, ""), two, tok2, three, tok3))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=official.EXTERNAL, help="folder for the table and its sidecar (default: rq2_growth/external)")
    ap.add_argument("--official", type=Path, default=official.OFFICIAL_CSV, help="the frozen official list (default: rq2_growth/external/official_list.csv)")
    ap.add_argument("--size", type=Path, default=outside.SIZE_PARQUET, help="the frozen size table (default: rq2_growth/external/model_size.parquet)")
    ap.add_argument("--line-scheme", choices=gf.LINE_SCHEMES, default=gf.DEFAULT_SCHEME, help="name rule of the base/instruct line (default: two, D-10 as locked)")
    ap.add_argument("--licence-scheme", choices=gf.LICENCE_SCHEMES, default=gf.DEFAULT_LICENCE_SCHEME, help="licence lists (default: literal, D-10 as written)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true", help="print the groups and the official-node labels for the one-time review; write nothing")
    mode.add_argument("--check", action="store_true", help="verify the frozen table instead of writing it")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.check:
            return check(args)
        return review(args) if args.review else freeze(args)
    except FreezeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
