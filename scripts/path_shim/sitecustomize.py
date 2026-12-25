"""Map the local symlinked input tree back to its logical Kaggle path."""

from __future__ import annotations

import os
from pathlib import Path


_root = os.environ.get("CASMI_LOCAL_INPUT_ROOT")
if _root:
    _input_root = Path(_root).resolve()
    _original_realpath = os.path.realpath

    def _local_realpath(path, *args, **kwargs):
        resolved = Path(_original_realpath(path, *args, **kwargs))
        try:
            relative = resolved.relative_to(_input_root)
        except ValueError:
            return str(resolved)
        return str(Path("/kaggle/input") / relative)

    os.path.realpath = _local_realpath

