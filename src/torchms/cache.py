"""The cache directory of torchms: downloaded weights, selections of datasets.

>>> import os
>>> os.environ["TORCHMS_CACHE"] = "/tmp/torchms-cache"
>>> cache_directory()
PosixPath('/tmp/torchms-cache')
>>> del os.environ["TORCHMS_CACHE"]
"""

from __future__ import annotations

import os
from pathlib import Path


def cache_directory() -> Path:
    """Directory of what torchms downloads or computes once.

    "$TORCHMS_CACHE" if set, else "$XDG_CACHE_HOME/torchms" or
    "~/.cache/torchms".
    """
    cache = os.environ.get("TORCHMS_CACHE")
    if cache is not None:
        return Path(cache)

    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "torchms"
