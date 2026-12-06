"""Edition-scoped alias graph materialization and provenance digesting.

A pressure dictionary edition only declares the aliases it changes ("局部别名").
At cutover we compose that edition's declared edges with the previous edition's
*effective* graph, keyed by source term within a category:

* an unchanged source term (one this edition does not mention) keeps resolving
  through the carried-over rule, tagged ``origin="inherited"`` with the
  ``source_edition_id`` that declared it — so untouched spellings still match;
* a source term this edition redeclares is authoritative: every prior rule for
  that ``(src_term, category)`` is dropped and the local rule takes its place,
  so the edition's own weight/standard wins and deprecated targets never
  resurface;
* a ``retract=True`` tombstone drops a prior ``(src_term, category)`` rule
  without contributing a mapping of its own.

Materializing once and persisting it with the edition makes cutover atomic:
alias resolution and replay both bind to the very same graph.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from valve_spec_query.core.wal_vault import canonical_sha256

from .contracts import AliasEdge
from .tarjan_equiv import DEFAULT_SPEC_EDGES


def _sort_key(edge: AliasEdge) -> tuple[str, str, str, str]:
    return (edge.category, edge.src_term, edge.dst_term, edge.standard_system)


def alias_edge_from_dict(data: dict[str, object]) -> AliasEdge:
    """Rebuild an AliasEdge from its serialized dictionary form."""
    return AliasEdge(
        src_term=str(data["src_term"]),
        dst_term=str(data["dst_term"]),
        category=str(data.get("category", "PRESSURE")),
        standard_system=str(data.get("standard_system", "GB/T")),
        weight=float(data.get("weight", 1.0)),
        bidirectional=bool(data.get("bidirectional", False)),
        origin=str(data.get("origin", "declared")),
        source_edition_id=(
            str(data["source_edition_id"]) if data.get("source_edition_id") is not None else None
        ),
        retract=bool(data.get("retract", False)),
    )


def merge_baseline_edges(declared: Sequence[AliasEdge]) -> tuple[AliasEdge, ...]:
    """Seed graph = built-in GB/T+ASME baseline overlaid with explicitly declared edges."""
    merged: dict[tuple[str, str, str], AliasEdge] = {
        (edge.src_term, edge.dst_term, edge.category): edge for edge in DEFAULT_SPEC_EDGES
    }
    for edge in declared:
        merged[(edge.src_term, edge.dst_term, edge.category)] = edge
    return tuple(sorted(merged.values(), key=_sort_key))


def materialize_effective_aliases(
    declared_edges: Sequence[AliasEdge],
    prior_effective_edges: Sequence[AliasEdge],
    edition_id: str,
    prior_edition_id: str | None = None,
) -> tuple[AliasEdge, ...]:
    """Compose an edition's declared rules over the previously effective graph.

    Merging is per ``(src_term, category)``: redeclaring a source term replaces
    the prior rule(s) for it, a tombstone removes them, and untouched source
    terms are inherited verbatim (retagged with provenance).
    """
    redeclared = {(edge.src_term, edge.category) for edge in declared_edges}
    retract_keys = {(edge.src_term, edge.category) for edge in declared_edges if edge.retract}

    effective: dict[tuple[str, str, str, str], AliasEdge] = {}
    for edge in prior_effective_edges:
        key = (edge.src_term, edge.category)
        if key in redeclared:
            # Local rule (or tombstone) supersedes this inherited mapping.
            continue
        inherited = replace(
            edge,
            origin="inherited",
            source_edition_id=edge.source_edition_id or prior_edition_id,
            retract=False,
        )
        effective[_sort_key(inherited)] = inherited

    for edge in declared_edges:
        if edge.retract:
            continue
        local = replace(
            edge,
            origin="declared",
            source_edition_id=edition_id,
            retract=False,
        )
        effective[_sort_key(local)] = local

    return tuple(sorted(effective.values(), key=_sort_key))


def alias_graph_digest(edges: Iterable[AliasEdge]) -> str:
    """Compute a deterministic digest covering mapping values and their provenance."""
    payload = [
        (
            edge.src_term,
            edge.dst_term,
            edge.category,
            edge.standard_system,
            round(edge.weight, 4),
            edge.bidirectional,
            edge.origin,
            edge.source_edition_id,
        )
        for edge in sorted(edges, key=_sort_key)
    ]
    return canonical_sha256(payload)


def inherited_categories(edges: Iterable[AliasEdge]) -> tuple[str, ...]:
    """Return sorted category names with at least one carried-over (inherited) rule.

    A category appears here iff this edition did not declare (or fully retract)
    every rule in it, i.e. some of its behavior is inherited from a prior edition.
    """
    return tuple(sorted({edge.category for edge in edges if edge.origin == "inherited"}))


def declared_categories(edges: Iterable[AliasEdge]) -> tuple[str, ...]:
    """Return sorted category names with at least one locally declared rule."""
    return tuple(sorted({edge.category for edge in edges if edge.origin == "declared"}))


def alias_graph_summary(edges: Sequence[AliasEdge]) -> dict[str, object]:
    """Summarize an effective graph as inherited vs locally declared coverage."""
    inherited = inherited_categories(edges)
    declared = declared_categories(edges)
    all_categories = sorted(set(inherited) | set(declared))
    return {
        "inherited_categories": list(inherited),
        "declared_categories": list(declared),
        "fully_inherited_categories": [
            c for c in inherited if c not in declared
        ],
        "partially_declared_categories": [
            c for c in declared if c in inherited
        ],
        "all_categories": all_categories,
        "rule_count": len(list(edges)),
    }
