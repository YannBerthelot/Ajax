"""Composable research-feature extensions for Ajax agents.

See :mod:`ajax.extensions.base` for the framework. Concrete extensions are
imported from their own modules; docs/guide/extensions.md lists them by
family.
"""

from ajax.extensions.base import (
    PHASES,
    Extension,
    ExtensionContext,
    ExtensionStack,
)

__all__ = ["PHASES", "Extension", "ExtensionContext", "ExtensionStack"]
