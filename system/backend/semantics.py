"""Shared backend label semantics."""

# Explicit batch decisions (including older labels available via history import).
BATCH_REVIEW_SOURCES = ("cluster_review", "similar_review", "scoped_review")

UNKNOWN_SPECIES = frozenset({
    "",
    "空",
    "无",
    "empty",
    "unknown",
    "unknow",
    "未知",
    "未知物种",
    "待确认",
    "待核实",
    "拒识/unknown",
})

# False-positive records also use the string "none" for a missing species.
# Whole-image feedback handles the explicit empty label separately.
FALSE_POSITIVE_UNKNOWN = UNKNOWN_SPECIES | {"none"}
IMAGE_FEEDBACK_UNKNOWN = UNKNOWN_SPECIES - {"空"}
