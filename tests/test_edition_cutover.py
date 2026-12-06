"""Regression tests for dictionary cutover alias-graph scope and replay binding."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from valve_spec_query.core.wal_vault import ValvePolicy, WalVault
from valve_spec_query.dict_edition_gate.service import DictEditionGateService
from valve_spec_query.dn_pn_lexer.service import DnPnLexerService
from valve_spec_query.flange_canon_map.contracts import AliasEdge
from valve_spec_query.flange_canon_map.edition_graph import (
    alias_graph_digest,
    alias_graph_summary,
    materialize_effective_aliases,
    merge_baseline_edges,
)
from valve_spec_query.flange_canon_map.service import FlangeCanonService
from valve_spec_query.overpressure_blocker.service import OverpressureBlockerService
from valve_spec_query.pressure_dict_hub.contracts import PressureRatingCurve
from valve_spec_query.pressure_dict_hub.edition_catalog import SEED_RATINGS
from valve_spec_query.pressure_dict_hub.service import PressureDictHubService
from valve_spec_query.spec_rewrite_journal.service import SpecRewriteJournalService
from valve_spec_query.valve_beam_rewriter.service import ValveBeamRewriterService

SEED_ALIASES = (
    AliasEdge('2"', "DN50", "DIAMETER", "GB/T", 1.0),
    AliasEdge("Class150", "PN20", "PRESSURE", "ASME", 0.96),
    AliasEdge("Class300", "PN50", "PRESSURE", "ASME", 0.96),
    AliasEdge("突面", "FLANGE_RF", "FLANGE", "HG/T", 1.0),
)


class TestEditionAliasCutover(unittest.TestCase):
    """Verify partial-alias cutover inherits untouched rules and retires stale ones."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = WalVault(Path(self.tmp.name) / "cutover.sqlite3")
        self.lexer = DnPnLexerService()
        self.hub = PressureDictHubService(self.vault)
        seed = self.hub.ensure_seed_edition(aliases=SEED_ALIASES)
        effective = tuple(
            AliasEdge(e.src_term, e.dst_term, e.category, e.standard_system, e.weight,
                      e.bidirectional, "declared", seed.edition_id, False)
            for e in merge_baseline_edges(tuple(SEED_ALIASES))
        )
        self.vault.replace_effective_alias_rules(seed.edition_id, effective, alias_graph_digest(effective))
        self.canon = FlangeCanonService()
        self.policy = ValvePolicy()
        self.blocker = OverpressureBlockerService(self.hub, self.policy)
        self.rewriter = ValveBeamRewriterService(self.vault, self.canon, self.hub, self.blocker, self.policy)
        self.gate = DictEditionGateService(self.vault, self.hub, self.canon)
        self.journal = SpecRewriteJournalService(self.vault, self.lexer, self.rewriter)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _promote(self, edition_id: str, version: int, aliases: tuple[AliasEdge, ...]) -> None:
        stage = self.gate.stage_edition(
            edition_id=edition_id,
            version_num=version,
            effective_from=f"{2026 + version}-01-01T00:00:00Z",
            effective_to=f"{2027 + version}-01-01T00:00:00Z",
            ratings=SEED_RATINGS,
            aliases=aliases,
            notes="cutover",
        )
        self.gate.promote_active(stage.edition_id, stage.lock_version, "cutover")

    def test_partial_alias_cutover_inherits_untouched_categories(self) -> None:
        """An edition declaring only PRESSURE must still resolve diameters/flanges."""
        self._promote("ed-local", 2, (AliasEdge("Class150", "PN16", "PRESSURE", "ASME", 0.9),))
        res = self.rewriter.rewrite(
            self.lexer.parse_query('2" 闸阀 Class150 突面 WCB'), 200.0, 1.35
        )
        self.assertIn("DIAMETER", res.inherited_categories)
        self.assertIn("FLANGE", res.inherited_categories)
        # Diameter and flange still normalize through the inherited graph.
        tokens = {b.canonical_model for b in res.branches}
        self.assertTrue(any("DN50" in m for m in tokens), tokens)
        self.assertTrue(any("FLANGE_RF" in m for m in tokens), tokens)
        # Class150 now resolves to the locally declared PN16.
        self.assertTrue(any("PN16" in m for m in tokens), tokens)

    def test_redeclared_source_replaces_inherited_mapping(self) -> None:
        """Redeclaring one source term must not leave the old target reachable."""
        self._promote(
            "ed-local-pressure", 2,
            (
                AliasEdge("Class150", "PN20", "PRESSURE", "ASME", 0.96),
                AliasEdge("Class300", "PN16", "PRESSURE", "ASME", 0.9),
            ),
        )
        res = self.rewriter.rewrite(self.lexer.parse_query("DN50 闸阀 Class300 WCB"), 200.0, 1.35)
        pressure_tokens = [
            p["token"] for b in res.branches for p in b.slot_provenance if p["slot_tag"] == "PRESSURE"
        ]
        self.assertIn("PN16", pressure_tokens)
        # The deprecated PN50 mapping for Class300 must not resurface.
        self.assertNotIn("PN50", pressure_tokens)

    def test_tombstone_retracts_specific_source_without_breaking_others(self) -> None:
        """A retract edge removes one source term while leaving siblings inherited."""
        self._promote(
            "ed-retract", 2,
            (AliasEdge('2"', "DN50", "DIAMETER", "GB/T", 1.0, retract=True),),
        )
        snap = self.hub.load_edition("ed-retract")
        diameter_sources = {e.src_term for e in snap.aliases if e.category == "DIAMETER"}
        self.assertNotIn('2"', diameter_sources)
        self.assertIn('4"', diameter_sources)

    def test_inheritance_provenance_and_summary_are_reported(self) -> None:
        """Result exposes the graph summary distinguishing inherited vs declared rules."""
        self._promote("ed-provenance", 2, (AliasEdge("Class150", "PN16", "PRESSURE", "ASME", 0.9),))
        res = self.rewriter.rewrite(self.lexer.parse_query('2" 闸阀 Class150 突面 WCB'), 200.0, 1.35)
        summary = res.alias_graph_summary
        self.assertIsNotNone(summary)
        self.assertIn("DIAMETER", summary["inherited_categories"])
        self.assertIn("PRESSURE", summary["declared_categories"])
        # Per-slot provenance distinguishes carried-over rules from local ones.
        dia = next(p for b in res.branches for p in b.slot_provenance if p["slot_tag"] == "DIAMETER")
        self.assertEqual(dia["origin"], "inherited")
        self.assertIsNotNone(dia["source_edition_id"])

    def test_promotion_materializes_graph_atomically_with_lock(self) -> None:
        """Promotion persists the effective graph and graph digest under the new lock."""
        stage = self.gate.stage_edition(
            edition_id="ed-atomic",
            version_num=2,
            effective_from="2027-01-01T00:00:00Z",
            effective_to="2028-01-01T00:00:00Z",
            ratings=SEED_RATINGS,
            aliases=(AliasEdge("Class150", "PN16", "PRESSURE", "ASME", 0.9),),
        )
        receipt = self.gate.promote_active(stage.edition_id, stage.lock_version, "atomic")
        loaded = self.hub.load_edition("ed-atomic")
        self.assertEqual(loaded.status, "ACTIVE")
        self.assertEqual(loaded.lock_version, receipt.new_lock_version)
        self.assertTrue(loaded.alias_graph_digest)
        self.assertEqual(alias_graph_digest(loaded.aliases), loaded.alias_graph_digest)

    def test_graph_summary_counts_inherited_and_declared(self) -> None:
        """alias_graph_summary reports fully inherited and partially declared categories."""
        edges = materialize_effective_aliases(
            (AliasEdge("Class150", "PN16", "PRESSURE", "ASME", 0.9),),
            tuple(merge_baseline_edges(())),
            "ed-x",
        )
        summary = alias_graph_summary(edges)
        self.assertIn("DIAMETER", summary["fully_inherited_categories"])
        self.assertIn("PRESSURE", summary["partially_declared_categories"])


class TestReplayGraphBinding(unittest.TestCase):
    """Verify replay binds to the recorded alias graph even after cutover."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = WalVault(Path(self.tmp.name) / "replay.sqlite3")
        self.lexer = DnPnLexerService()
        self.hub = PressureDictHubService(self.vault)
        seed = self.hub.ensure_seed_edition(aliases=SEED_ALIASES)
        effective = tuple(
            AliasEdge(e.src_term, e.dst_term, e.category, e.standard_system, e.weight,
                      e.bidirectional, "declared", seed.edition_id, False)
            for e in merge_baseline_edges(tuple(SEED_ALIASES))
        )
        self.vault.replace_effective_alias_rules(seed.edition_id, effective, alias_graph_digest(effective))
        self.canon = FlangeCanonService()
        self.policy = ValvePolicy()
        self.blocker = OverpressureBlockerService(self.hub, self.policy)
        self.rewriter = ValveBeamRewriterService(self.vault, self.canon, self.hub, self.blocker, self.policy)
        self.gate = DictEditionGateService(self.vault, self.hub, self.canon)
        self.journal = SpecRewriteJournalService(self.vault, self.lexer, self.rewriter)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _record(self, journal_id: str) -> None:
        tree = self.rewriter.rewrite(self.lexer.parse_query('2" 闸阀 Class150 突面 WCB'), 200.0, 1.35)
        self.journal.record(tree, 200.0, 1.35, journal_id=journal_id)

    def _cut_over(self) -> None:
        stage = self.gate.stage_edition(
            edition_id="ed-new",
            version_num=2,
            effective_from="2027-01-01T00:00:00Z",
            effective_to="2028-01-01T00:00:00Z",
            ratings=SEED_RATINGS,
            aliases=(AliasEdge('2"', "DN50", "DIAMETER", "GB/T", 1.0, retract=True),),
            notes="retract diameter",
        )
        self.gate.promote_active(stage.edition_id, stage.lock_version, "cutover")

    def test_replay_against_original_edition_survives_cutover(self) -> None:
        """Recording binds the original graph, so replay stays exact after a cutover."""
        self._record("jr-bind")
        self._cut_over()
        audit = self.journal.replay("jr-bind")
        self.assertTrue(audit.hash_match)
        self.assertEqual(audit.drift_summary, "EXACT_REPLAY_MATCH")
        self.assertTrue(audit.alias_graph_bound)

    def test_replay_against_new_edition_reports_drift_with_original_graph(self) -> None:
        """Replaying against the new edition keeps the recorded graph and reports drift."""
        self._record("jr-drift")
        self._cut_over()
        audit = self.journal.replay("jr-drift", target_edition_id="ed-new")
        self.assertFalse(audit.hash_match)
        self.assertIn("EDITION_DRIFT", audit.drift_summary)
        self.assertTrue(audit.alias_graph_bound)
        self.assertEqual(
            audit.recorded_alias_graph_digest, audit.replayed_alias_graph_digest
        )


if __name__ == "__main__":
    unittest.main()
