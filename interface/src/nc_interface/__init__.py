"""Search interface, REST API, MCP server and hive bridge for Goodfire's neuron communities of Llama-3.1-8B.

The same surfaces serve a *local release* built from a world of the ``neuron_communities`` pipeline
(:class:`LocalSource`; ``communities local build``, then ``NC_LOCAL_RELEASE=DIR`` or ``--local DIR``).
The builder, :mod:`nc_interface.localworld`, needs numpy and is not imported here.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .catalog import NotFound
from .config import Settings
from .local import LocalReleaseError, LocalSource
from .models import CommunityDetail, CommunitySummary, NeuronRef, Prompt, parse_neuron
from .search import SearchQuery, SearchResponse
from .service import Communities, MirrorRequest

__all__ = [
    "Communities",
    "CommunityDetail",
    "CommunitySummary",
    "LocalReleaseError",
    "LocalSource",
    "MirrorRequest",
    "NeuronRef",
    "NotFound",
    "Prompt",
    "SearchQuery",
    "SearchResponse",
    "Settings",
    "__version__",
    "parse_neuron",
]
