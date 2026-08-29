"""Errors that must stop a build or request rather than silently degrade."""


class EngineError(RuntimeError):
    """Base class for operator-visible engine failures."""


class ProfileError(EngineError, ValueError):
    """A profile is missing, malformed, or violates an isolation rule."""


class ProvenanceError(EngineError):
    """The runtime does not match the immutable vendor manifest."""


class PatchError(EngineError):
    """A patch queue operation was not safe to apply."""


class StateError(EngineError):
    """A recurrent/request state transition violated ownership."""
