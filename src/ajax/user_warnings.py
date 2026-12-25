"""Warnings about how Ajax is called, shown at the caller's own line.

A warning names the line it is attributed to. With a fixed stacklevel that
line is an Ajax one whenever the code that noticed the problem sits a frame
deeper than usual, or runs while JAX traces a function. These warnings name
the first line outside Ajax, JAX and generated code (the
constructor of a dataclass is generated code): the user's call."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from typing import Any

import jax


def _folder(module_file: str) -> str:
    # With the separator, a sibling folder whose name starts the same
    # ("ajax_tools") is not taken for the package.
    return os.path.dirname(os.path.abspath(module_file)) + os.sep


#: The frames a warning skips: Ajax's own, JAX's while it traces, and code
#: generated at run time, whose file name opens on "<".
SKIPPED_PREFIXES = (_folder(__file__), _folder(jax.__file__), "<")


def warn_user(message: str, category: type[Warning] = UserWarning) -> None:
    """warnings.warn, attributed to the first frame outside Ajax, JAX
    and generated code."""
    # stacklevel=2 is what skip_file_prefixes sets anyway: counting starts at
    # warn_user's caller, past the skipped frames.
    warnings.warn(message, category, stacklevel=2, skip_file_prefixes=SKIPPED_PREFIXES)


def renamed_names(module: str, renames: dict[str, Any]) -> Callable[[str], Any]:
    """A module's attribute-lookup hook keeping its renamed names importable, each
    with a FutureWarning naming its replacement, until a later release
    removes them (CLAUDE.md, refactoring rule 10: expand, then contract).
    renames maps each old name to the object now under its new name."""

    def __getattr__(name: str) -> Any:
        if name in renames:
            new = renames[name]
            warn_user(
                f"{module}.{name} is now {new.__name__}; the old name still"
                " works and goes in a later release.",
                FutureWarning,
            )
            return new
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
