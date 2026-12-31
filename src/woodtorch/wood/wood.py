class Wood:
    """Base class for all species. Subclasses set a unique ``name``."""

    name: str

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
