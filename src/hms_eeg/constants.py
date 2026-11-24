"""Dataset schema shared by the audit, split, training and evaluation scripts."""

VOTE_COLUMNS = (
    "seizure_vote",
    "lpd_vote",
    "gpd_vote",
    "lrda_vote",
    "grda_vote",
    "other_vote",
)

CLASS_NAMES = ("SZ", "LPD", "GPD", "LRDA", "GRDA", "Other")
