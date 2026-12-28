"""Exceptions shared by every layer."""


class JbvbsError(Exception):
    """Base for errors whose message is safe and useful to show to the user."""


class Cancelled(JbvbsError):
    """The user cancelled the job."""


class FitsReadError(JbvbsError):
    """A FITS file could not be read or holds no usable image."""


class InsufficientData(JbvbsError):
    """The dataset cannot support this analysis. This is a result, not a failure."""
