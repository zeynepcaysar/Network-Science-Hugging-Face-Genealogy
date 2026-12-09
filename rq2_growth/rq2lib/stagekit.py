"""Shared run and note helpers of the RQ2 stage scripts (plan 06-01, round-3 IN-03, D-17).

The nine small helpers every kernel and fitness stage needs: iso (epoch seconds as text), supplement_md5 (the md5 of the date
supplement from its provenance sidecar), or_nan, peak_memory_mb (observation only), all_true_to_none (a mask that is everything
becomes None, so row_data skips the indexing), number_of, select, pick (the lookups the generated notes make in the tables) and
or_dash (a number or 'n/a'). They moved here unchanged from rq2_growth/kernel_families.py so the Phase 6 stages and the pack
import them from rq2lib and not from a stage script. kernel_families re-exports the nine under the same names, because
kernel_fe, kernel_age, kernel_official and kernel_sensitivity call them as families.<name>; tests/test_stagekit.py pins that
the two names are one object and tests/test_kernel_stage.py pins that the stage outputs did not change a byte. The unit builder
stays in kernel_families.py: no Phase 6 stage builds kernel units (D-17: move only what Phase 6 needs).
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import load


def iso(seconds):
    """Epoch seconds as 'YYYY-MM-DDTHH:MM:SSZ'."""
    return datetime.fromtimestamp(int(seconds), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def supplement_md5():
    """The csv_md5 recorded in the date supplement's provenance sidecar (load.supplement_sec has checked the file against it)."""
    sidecar = load.SUPPLEMENT.with_name(load.SUPPLEMENT.stem + ".provenance.json")
    md5 = json.loads(sidecar.read_text(encoding="utf-8")).get("csv_md5")
    if not md5:
        raise ValueError(f"{sidecar} has no csv_md5 - the sidecar of the date supplement is incomplete")
    return md5


def or_nan(value):
    """None (a row without k_trunc) as NaN, so the written cell is empty."""
    return float("nan") if value is None else value


def peak_memory_mb():
    """Peak resident memory of this process in MB, or None when the platform offers no way to read it (observation only)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except ImportError:
        pass
    try:  # Windows: PeakWorkingSetSize through psapi
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def all_true_to_none(mask):
    """None for a missing or all-True mask, so row_data skips the indexing of a pool that is everything."""
    return None if mask is None or bool(np.all(mask)) else np.asarray(mask, bool)


def number_of(numbers, version, group, name, series=""):
    """The text of one numbers-file value; KeyError when the row is missing or not unique."""
    rows = numbers[(numbers["version"] == version) & (numbers["family"] == group) & (numbers["series"] == series)
                   & (numbers["name"] == name)]
    if len(rows) != 1:
        raise KeyError(f"numbers file has {len(rows)} rows for version={version!r} group={group!r} series={series!r} name={name!r}")
    return rows["value"].iloc[0]


def select(frame, **where):
    """The rows of frame whose columns equal the given values."""
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= (frame[column] == value).to_numpy(bool)
    return frame[keep]


def pick(frame, **where):
    """The one row of frame with these column values (KeyError when it is missing or not unique)."""
    rows = select(frame, **where)
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} rows for {where}")
    return rows.iloc[0]


def or_dash(value, fmt):
    """fmt(value), or 'n/a' for a missing number."""
    return "n/a" if pd.isna(value) or not np.isfinite(float(value)) else fmt(value)
