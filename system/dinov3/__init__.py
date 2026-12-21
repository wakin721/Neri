"""DINOv3 core package with joint Ridge-Within model."""

from importlib import import_module

_EXPORTS = {
    "DinoV3RidgeWithinModel": ".model",
    "WithinReferenceUpdater": ".model",
    "HierarchicalRidgeHead": ".hierarchical_ridge_head",
    "IncrementalHierarchicalRidgeHead": ".incremental_hierarchical_ridge_head",
    "SpeciesFeatureCacheRidgeHead": ".species_feature_cache_ridge_head",
    "fit_unknown_threshold": ".balanced_unknown_calibration",
    "adaptive_sequence_fuse": ".model",
    "resolve_target_tracks": ".model",
    "score_cpu": ".model",
    "top75": ".model",
    "sequence_mean": ".model",
    "standardize": ".model",
    "unit": ".model",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *__all__})
