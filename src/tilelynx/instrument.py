"""Source diagnostics and content identity."""

import hashlib


class Unsupported(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()
