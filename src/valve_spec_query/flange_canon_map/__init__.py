"""Flange and nominal diameter canonical equivalence map with Tarjan cycle detection."""

from .contracts import AliasEdge, CanonResolution, CycleDiagnostic
from .edition_graph import (
    alias_edge_from_dict,
    alias_graph_digest,
    alias_graph_summary,
    declared_categories,
    inherited_categories,
    materialize_effective_aliases,
    merge_baseline_edges,
)
from .service import FlangeCanonService

__all__ = [
    "AliasEdge",
    "CanonResolution",
    "CycleDiagnostic",
    "FlangeCanonService",
    "alias_edge_from_dict",
    "alias_graph_digest",
    "alias_graph_summary",
    "declared_categories",
    "inherited_categories",
    "materialize_effective_aliases",
    "merge_baseline_edges",
]
