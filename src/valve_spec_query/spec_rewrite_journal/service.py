"""Service facade for WAL journaling and deterministic edition replay auditing."""

from __future__ import annotations

import json

from valve_spec_query.core.wal_vault import ValveSpecError, WalVault
from valve_spec_query.dn_pn_lexer.service import DnPnLexerService
from valve_spec_query.flange_canon_map.contracts import AliasEdge
from valve_spec_query.flange_canon_map.edition_graph import (
    alias_edge_from_dict,
    alias_graph_digest,
)
from valve_spec_query.valve_beam_rewriter.contracts import RewriteTreeResult
from valve_spec_query.valve_beam_rewriter.service import ValveBeamRewriterService

from .contracts import JournalEntry, ReplayAuditResult
from .replay_auditor import RewriteJournalStore


class SpecRewriteJournalService:
    """Service recording rewrite outcomes and auditing deterministic edition replay."""

    def __init__(
        self,
        vault: WalVault,
        lexer: DnPnLexerService,
        rewriter: ValveBeamRewriterService,
    ) -> None:
        self._store = RewriteJournalStore(vault)
        self._lexer = lexer
        self._rewriter = rewriter

    def record(
        self,
        result: RewriteTreeResult,
        operating_temp_c: float,
        operating_pressure_mpa: float,
        journal_id: str | None = None,
    ) -> JournalEntry:
        """Persist a rewrite tree and its overpressure intercept tickets to WAL."""
        return self._store.append_record(
            result=result,
            operating_temp_c=operating_temp_c,
            operating_pressure_mpa=operating_pressure_mpa,
            journal_id=journal_id,
        )

    def _recorded_alias_graph(self, row_graph_json: object) -> tuple[AliasEdge, ...] | None:
        raw = str(row_graph_json or "[]")
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(decoded, list) or not decoded:
            return None
        return tuple(alias_edge_from_dict(edge) for edge in decoded)

    def replay(self, journal_id: str, target_edition_id: str | None = None) -> ReplayAuditResult:
        """Replay a stored query bound to the alias graph recorded at write time.

        When replaying against a different edition, the recorded graph is used for
        alias resolution and the target edition supplies the rating curves/safety
        envelope, so the historical query can never silently lose its original
        diameter/flange/alias mapping.
        """
        entry, _tree = self._store.fetch_entry(journal_id)
        raw_graph = self._store.fetch_raw_alias_graph(journal_id)
        recorded_graph = self._recorded_alias_graph(raw_graph)
        replay_edition = target_edition_id or entry.edition_id
        lexed = self._lexer.parse_query(entry.raw_query)
        replayed = self._rewriter.rewrite(
            lexer_report=lexed,
            operating_temp_c=entry.operating_temp_c,
            operating_pressure_mpa=entry.operating_pressure_mpa,
            edition_id=replay_edition,
            use_cache=False,
            alias_edges=recorded_graph,
        )
        matched = replayed.tree_hash == entry.tree_hash
        if matched:
            summary = "EXACT_REPLAY_MATCH"
        elif replay_edition != entry.edition_id:
            summary = f"EDITION_DRIFT_{entry.edition_id}_TO_{replay_edition}"
        else:
            summary = "CONFIG_OR_POLICY_DRIFT"
        graph_digest_recorded = entry.alias_graph_digest or (
            alias_graph_digest(recorded_graph) if recorded_graph is not None else ""
        )
        # Whether replay actually resolved aliases against the recorded graph: if a
        # graph was recorded, replay must have reproduced its digest exactly.
        graph_bound = recorded_graph is not None and (
            replayed.alias_graph_digest == graph_digest_recorded
        )
        return ReplayAuditResult(
            journal_id=entry.journal_id,
            recorded_edition_id=entry.edition_id,
            replay_edition_id=replay_edition,
            recorded_tree_hash=entry.tree_hash,
            replayed_tree_hash=replayed.tree_hash,
            hash_match=matched,
            recorded_blocked_count=entry.blocked_count,
            replayed_blocked_count=len(replayed.blocked_tickets),
            drift_summary=summary,
            recorded_alias_graph_digest=graph_digest_recorded,
            replayed_alias_graph_digest=replayed.alias_graph_digest,
            alias_graph_bound=graph_bound,
        )

    def recent_entries(self, limit: int = 20) -> list[JournalEntry]:
        """List recent journal records."""
        return self._store.list_recent(limit=limit)

    def list_overpressure_blocks(self, journal_id: str | None = None) -> list[dict[str, object]]:
        """List persisted overpressure intercept records."""
        return self._store.list_blocks(journal_id=journal_id)
