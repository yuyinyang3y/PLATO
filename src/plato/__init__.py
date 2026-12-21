"""PLATO model interfaces. Optional dependencies are imported on first use."""

__all__ = ["PLATOTokenizer", "PLATOPolicy", "Pi05Policy"]


def __getattr__(name):
    if name == "PLATOTokenizer":
        from .tokenizer.modeling import PLATOTokenizer

        return PLATOTokenizer
    if name == "PLATOPolicy":
        from .policies.walloss.policy import PLATOPolicy

        return PLATOPolicy
    if name == "Pi05Policy":
        from .policies.pi05.policy import Pi05Policy

        return Pi05Policy
    raise AttributeError(name)
