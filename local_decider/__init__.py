"""Local Decider: one sentence in, a small local decision model out."""


def load(name, cpu=False):
    """A finished model, ready to use. See use.py."""
    from .use import Model
    return Model(name, cpu)
