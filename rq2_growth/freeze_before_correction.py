"""Freeze the values from before the correction of 2026-12-27 for the notes that print them beside the present ones (MODEL-03 to MODEL-06).

Run once:   python rq2_growth/freeze_before_correction.py
Input:  results/rq2/ladder_table.csv, family_holdout.csv, forecast.csv, alpha_diag.csv and numbers_condensation.csv as they stood in commit rq2lib.correction.COMMIT, read with `git show`: the repository with its history
        is needed for this one script and for no other stage. No data file and no replicate file is read.
Output: results/rq2/before_correction.csv (rq2lib.correction: the counted rows that the correction could change, then the readings of the two notes without a
        score, every cell as the text it was). A second run gives the same
        bytes. HFG_RESULTS replaces results/.
Exit codes: 0 done; 1 the commit or one of the files is not in the history.
"""
import io
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE):  # repo root (load.py) and this folder (rq2lib), whatever the working directory
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pandas as pd  # noqa: E402

import load  # noqa: E402
from rq2lib import correction  # noqa: E402


def table_at(name, commit=correction.COMMIT):
    """One results table as text cells, as it stood in a commit; FileNotFoundError when the history does not have it."""
    done = subprocess.run(["git", "show", f"{commit}:results/rq2/{name}.csv"], capture_output=True, cwd=str(HERE.parent))
    if done.returncode:
        raise FileNotFoundError(f"results/rq2/{name}.csv is not in commit {commit}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return pd.read_csv(io.BytesIO(done.stdout), dtype=str, keep_default_na=False)


def main():
    try:
        rows = pd.concat([correction.frozen_rows({name: table_at(name) for name in correction.CHANGED}),
                          correction.frozen_readings(table_at("alpha_diag"), table_at("numbers_condensation"))], ignore_index=True)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {load.save_table(rows, correction.NAME, correction.RQ)}: {len(rows)} rows of commit {correction.COMMIT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
