"""The verdict of the rule test on networks that age: the sentence, the trigger and the counts (AGE-01; D-06).

D-06 (user, decided before any network was labelled, 2026-12-10): fitness-rule-3 is run unchanged on networks grown with popularity
and aging and no fitness (cell pop_aging) and on networks with popularity, fitness and aging (cell pop_fitness_aging), on every
version. If any network without fitness, on any version, is labelled M2 or fitness_only (CALLED_FITNESS), the finding becomes SENTENCE.
An undetermined label does not trigger it; it is counted and printed. One such network on any version triggers it for the whole
finding. The networks with fitness are labelled and reported but never decide the sentence.

When the sentence is not triggered the text is NOT_TRIGGERED filled with two counts and nothing else: D-06 agreed the wording of the
triggered case only, and ten networks per version cannot show what aging can or cannot produce, so no statement about that is made.

This module holds the constants and the decision and imports the standard library only: it reads no rule, no table and no network,
so the order in which it was committed (before the first label) is the proof that the wording was not chosen to fit the result.

    result = verdict(rows)            # rows: dicts with version, cell and label
    text = finding(result)            # SENTENCE when result["triggered"], else NOT_TRIGGERED filled with the counts
"""
SENTENCE = "popularity, plus fitness or aging that we cannot separate"  # D-06; keeps the spelling "aging" (the pack spells "ageing" elsewhere)
NOT_TRIGGERED = ("The rule read fitness in none of the {n_networks} simulated networks with popularity and aging but without fitness; "
                 "{n_undetermined} of them were undetermined.")
CALLED_FITNESS = ("M2", "fitness_only")  # the labels that say "fitness found"; undetermined is not one of them
NO_FITNESS_CELL = "pop_aging"            # popularity and aging, no fitness: the cell that decides the sentence
CELLS = (NO_FITNESS_CELL, "pop_fitness_aging")
LABELS = ("M0", "M1", "fitness_only", "M2", "undetermined")  # the labels of fitness-rule-3 (tests/test_aging_rule.py checks them against it)
UNDETERMINED = "undetermined"


def verdict(rows):
    """{triggered, n_called, n_undetermined, n_networks} over the no-fitness networks of rows (dicts with version, cell and label).

    Every version counts; triggered is True when at least one row of NO_FITNESS_CELL has a label of CALLED_FITNESS. ValueError for a row
    with a cell or a label that is not known, and for rows without any network of NO_FITNESS_CELL (no verdict can be made from none).
    """
    n_called = n_undetermined = n_networks = 0
    for row in rows:
        cell, label = row["cell"], row["label"]
        if cell not in CELLS:
            raise ValueError(f"unknown cell {cell!r}; the cells are {list(CELLS)}")
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r} (version {row.get('version')!r}, cell {cell!r}); the labels are {list(LABELS)}")
        if cell != NO_FITNESS_CELL:
            continue
        n_networks += 1
        n_called += label in CALLED_FITNESS
        n_undetermined += label == UNDETERMINED
    if n_networks == 0:
        raise ValueError(f"no network of the cell {NO_FITNESS_CELL!r} among the rows: there is nothing to decide from")
    return {"triggered": bool(n_called > 0), "n_called": int(n_called), "n_undetermined": int(n_undetermined), "n_networks": int(n_networks)}


def finding(result):
    """SENTENCE when the result is triggered, else NOT_TRIGGERED filled with n_networks and n_undetermined (counts only)."""
    if result["triggered"]:
        return SENTENCE
    return NOT_TRIGGERED.format(n_networks=result["n_networks"], n_undetermined=result["n_undetermined"])
