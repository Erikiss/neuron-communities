"""Search interface, REST API, MCP server and hive bridge for Goodfire's neuron communities of Llama-3.1-8B."""

from __future__ import annotations

__version__ = "0.1.0"

from .catalog import NotFound
from .config import Settings
from .models import CommunityDetail, CommunitySummary, NeuronRef, Prompt, parse_neuron
from .search import SearchQuery, SearchResponse
from .service import Communities, MirrorRequest

__all__ = [
    "Communities",
    "CommunityDetail",
    "CommunitySummary",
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
