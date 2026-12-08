"""Internal exception used to reject malformed source rolls."""


class Reject(Exception):
    """Raised when a source roll violates any format requirement."""
