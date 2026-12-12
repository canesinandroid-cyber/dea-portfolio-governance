"""Data envelopment analysis (DEA) tools for the governance of R&D portfolios: data reconciliation,
bootstrap inference and scale diagnostics."""
from . import core, diagnostics
from .assess import assess

__version__ = "1.0.0"
__all__ = ["core", "diagnostics", "assess", "__version__"]
