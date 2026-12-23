"""Shared backend label semantics."""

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
