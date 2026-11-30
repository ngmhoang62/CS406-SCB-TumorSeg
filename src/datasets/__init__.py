"""Full-volume data loaders; standalone sidecar preparation needs no training runtime."""

__all__ = ["IP_CHANNELS", "MAMA_MIA_Dataset", "build_loaders"]


def __getattr__(name):
    if name in __all__:
        from . import mama_mia
        return getattr(mama_mia, name)
    raise AttributeError(name)
