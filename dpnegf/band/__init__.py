"""Band-structure properties and bandgap-cache recovery."""

from dpnegf.band.bandgap_cache import BandGapCacheInspection, BandGapCacheInspector

__all__ = ["BandGapCacheInspection", "BandGapCacheInspector", "EffectiveMassCalculator"]


def __getattr__(name):
    if name == "EffectiveMassCalculator":
        from dpnegf.band.effective_mass import EffectiveMassCalculator

        return EffectiveMassCalculator
    raise AttributeError(name)
