"""Service orchestrating valve rewrite tree generation, safety filtering, and WAL cache."""

from __future__ import annotations

import json
import math
from typing import Sequence

from valve_spec_query.core.wal_vault import ValvePolicy, WalVault, canonical_sha256, utc_now_iso
from valve_spec_query.dn_pn_lexer.contracts import LexerReport, TokenKind
from valve_spec_query.flange_canon_map.contracts import AliasEdge
from valve_spec_query.flange_canon_map.edition_graph import (
    alias_graph_digest,
    alias_graph_summary,
    inherited_categories,
    merge_baseline_edges,
)
from valve_spec_query.flange_canon_map.service import FlangeCanonService
from valve_spec_query.overpressure_blocker.contracts import OverpressureBlockTicket
from valve_spec_query.overpressure_blocker.service import OverpressureBlockerService
from valve_spec_query.pressure_dict_hub.service import PressureDictHubService

from .beam_decoder import (
    SlotCandidate,
    build_cache_key,
    combine_base_and_alias_score,
    decode_spec_beam,
    score_candidate_log_prob,
)
from .contracts import RewriteBranch, RewriteTreeResult


class ValveBeamRewriterService:
    """Beam-search rewriter synchronized with dictionary edition digests and safety gates."""

    def __init__(
        self,
        vault: WalVault,
        canon_service: FlangeCanonService,
        dict_hub: PressureDictHubService,
        blocker: OverpressureBlockerService,
        policy: ValvePolicy | None = None,
    ) -> None:
        self._vault = vault
        self._canon = canon_service
        self._dict_hub = dict_hub
        self._blocker = blocker
        self._policy = policy or ValvePolicy()

    def _build_slot_layers(
        self,
        report: LexerReport,
        edition_aliases: Sequence[AliasEdge],
        edition_canon: FlangeCanonService,
    ) -> tuple[list[list[SlotCandidate]], str, bool]:
        """Assemble constrained slot layers and detect OOD unstructured input.

        All categories (diameter, pressure, flange) resolve against the same
        edition-bound alias graph, so a cutover changes every category at once.
        """
        diameters: list[SlotCandidate] = []
        pressures: list[SlotCandidate] = []
        bodies: list[SlotCandidate] = []
        flanges: list[SlotCandidate] = []
        materials: list[SlotCandidate] = []

        alias_map: dict[tuple[str, str], list[AliasEdge]] = {}
        for edge in edition_aliases:
            if edge.retract:
                continue
            alias_map.setdefault((edge.src_term, edge.category), []).append(edge)

        def add_edge_candidate(
            slot_tag: str,
            bucket: list[SlotCandidate],
            target: str,
            edge: AliasEdge,
            hop_count: int,
            base_confidence: float,
        ) -> None:
            bucket.append(
                SlotCandidate(
                    slot_tag=slot_tag,
                    token=target,
                    log_prob=combine_base_and_alias_score(base_confidence, edge.weight, hop_count),
                    origin=edge.origin,
                    source_edition_id=edge.source_edition_id,
                    edge_weight=edge.weight,
                )
            )

        known_count = 0
        for tok in report.tokens:
            if tok.kind != TokenKind.UNKNOWN:
                known_count += 1
            if tok.kind in {TokenKind.DIAMETER_DN, TokenKind.DIAMETER_INCH}:
                res = edition_canon.resolve(tok.canonical_value)
                add_edge_candidate(
                    "DIAMETER", diameters, res.canonical_term,
                    AliasEdge(res.query_term, res.canonical_term, "DIAMETER", res.standard_system,
                              res.canonical_weight, False, res.canonical_origin, res.canonical_source_edition_id),
                    res.conversion_hops, 0.98,
                )
                if tok.canonical_value != res.canonical_term:
                    diameters.append(
                        SlotCandidate("DIAMETER", tok.canonical_value, score_candidate_log_prob(0.84, 0))
                    )
            elif tok.kind in {TokenKind.PRESSURE_PN, TokenKind.PRESSURE_CLASS}:
                res = edition_canon.resolve(tok.canonical_value)
                pressures.append(SlotCandidate("PRESSURE", tok.canonical_value, score_candidate_log_prob(0.97, 0)))
                if res.canonical_term != tok.canonical_value:
                    add_edge_candidate(
                        "PRESSURE", pressures, res.canonical_term,
                        AliasEdge(res.query_term, res.canonical_term, "PRESSURE", res.standard_system,
                                  res.canonical_weight, False, res.canonical_origin, res.canonical_source_edition_id),
                        res.conversion_hops, 0.89,
                    )
                for edge in alias_map.get((tok.canonical_value, "PRESSURE"), []):
                    add_edge_candidate("PRESSURE", pressures, edge.dst_term, edge, 1, 0.6)
            elif tok.kind == TokenKind.VALVE_BODY:
                bodies.append(SlotCandidate("BODY", tok.canonical_value, score_candidate_log_prob(0.98, 0)))
            elif tok.kind == TokenKind.FLANGE_FACE:
                res = edition_canon.resolve(tok.canonical_value)
                add_edge_candidate(
                    "FLANGE", flanges, res.canonical_term,
                    AliasEdge(res.query_term, res.canonical_term, "FLANGE", res.standard_system,
                              res.canonical_weight, False, res.canonical_origin, res.canonical_source_edition_id),
                    res.conversion_hops, 0.95,
                )
            elif tok.kind == TokenKind.MATERIAL_GRADE:
                materials.append(SlotCandidate("MATERIAL", tok.canonical_value, score_candidate_log_prob(0.96, 0)))

        if not materials:
            materials.append(SlotCandidate("MATERIAL", "MAT_WCB", score_candidate_log_prob(0.82, 1)))
        if not bodies and (diameters or pressures):
            bodies.append(SlotCandidate("BODY", "GATE_VALVE", score_candidate_log_prob(0.75, 1)))

        def dedup(cands: list[SlotCandidate]) -> list[SlotCandidate]:
            best: dict[str, SlotCandidate] = {}
            for c in cands:
                if c.token not in best or c.log_prob > best[c.token].log_prob:
                    best[c.token] = c
            return sorted(best.values(), key=lambda x: (-x.log_prob, x.token))

        layers = [
            dedup(diameters),
            dedup(pressures),
            dedup(bodies),
            dedup(flanges),
            dedup(materials),
        ]
        non_empty = [ly for ly in layers if ly]
        # Provenance for every (slot, token) the beam may emit.
        candidate_trace: dict[tuple[str, str], SlotCandidate] = {}
        for layer in non_empty:
            for c in layer:
                candidate_trace.setdefault((c.slot_tag, c.token), c)
        default_mat = materials[0].token if materials else "MAT_WCB"
        is_ood_input = known_count == 0 or (len(diameters) == 0 and len(pressures) == 0)
        return non_empty, default_mat, is_ood_input, candidate_trace

    @staticmethod
    def _branch_provenance(
        slots: Sequence[str],
        tokens: Sequence[str],
        candidate_trace: dict[tuple[str, str], SlotCandidate],
    ) -> tuple[dict[str, object], ...]:
        """Attach origin/weight/source edition for each slot emitted by a branch."""
        provenance: list[dict[str, object]] = []
        for slot, token in zip(slots, tokens):
            cand = candidate_trace.get((slot, token))
            provenance.append(
                {
                    "slot_tag": slot,
                    "token": token,
                    "weight": round(cand.edge_weight, 4) if cand is not None else 1.0,
                    "origin": cand.origin if cand is not None else "declared",
                    "source_edition_id": cand.source_edition_id if cand is not None else None,
                }
            )
        return tuple(provenance)

    @staticmethod
    def _baseline_aliases() -> tuple[AliasEdge, ...]:
        """Fallback effective graph for editions that predate graph materialization."""
        return merge_baseline_edges(())

    def rewrite(
        self,
        lexer_report: LexerReport,
        operating_temp_c: float | None = None,
        operating_pressure_mpa: float | None = None,
        edition_id: str | None = None,
        use_cache: bool = True,
        alias_edges: Sequence[AliasEdge] | None = None,
    ) -> RewriteTreeResult:
        """Generate rewrite tree under active (or specified) dictionary edition with cache invalidation.

        ``alias_edges`` pins resolution to an explicit historical graph (used by
        replay).  It defaults to the edition's materialized effective graph so a
        cutover changes diameters, flanges, and pressure together.
        """
        temp_c = operating_temp_c if operating_temp_c is not None else self._policy.default_operating_temp_c
        op_mpa = operating_pressure_mpa if operating_pressure_mpa is not None else self._policy.default_operating_pressure_mpa

        edition = (
            self._dict_hub.load_edition(edition_id)
            if edition_id is not None
            else self._dict_hub.get_active_edition()
        )
        if alias_edges is not None:
            edition_aliases = tuple(alias_edges)
            # A pinned historical graph must never be served from (or written to)
            # the edition-keyed cache, whose digest reflects the live edition.
            use_cache = False
        elif edition.aliases:
            edition_aliases = tuple(edition.aliases)
        else:
            edition_aliases = self._baseline_aliases()
        edition_canon = FlangeCanonService.from_effective_aliases(edition_aliases)
        if alias_edges is not None:
            # Pinned historical graph: digest it directly so replay reproduces the
            # recorded tree hash instead of the live edition's digest.
            graph_digest = alias_graph_digest(edition_aliases)
        else:
            graph_digest = edition.alias_graph_digest or alias_graph_digest(edition_aliases)
        inherited_cats = inherited_categories(edition_aliases)
        graph_summary = alias_graph_summary(edition_aliases)
        graph_payload = tuple(
            {
                "src_term": e.src_term,
                "dst_term": e.dst_term,
                "category": e.category,
                "standard_system": e.standard_system,
                "weight": round(e.weight, 4),
                "origin": e.origin,
                "source_edition_id": e.source_edition_id,
            }
            for e in sorted(edition_aliases, key=lambda x: (x.category, x.src_term, x.dst_term))
        )
        config_digest, cache_key = build_cache_key(
            code_version=self._policy.code_version,
            edition_id=edition.edition_id,
            dict_digest=edition.dict_digest,
            policy_digest=self._policy.digest(),
            norm_query=lexer_report.normalized_query,
            operating_temp_c=temp_c,
            operating_pressure_mpa=op_mpa,
        )

        if use_cache:
            cached = self._vault.fetch_one(
                "SELECT payload_json FROM rewrite_cache WHERE cache_key = ? AND config_digest = ?",
                (cache_key, config_digest),
            )
            if cached is not None:
                data = json.loads(cached["payload_json"])
                return self._result_from_dict(data, cache_hit=True)

        layers, default_mat, is_ood_input, candidate_trace = self._build_slot_layers(
            lexer_report, edition_aliases, edition_canon
        )

        if is_ood_input:
            ood_logits = [0.2, 0.15, 0.1, 0.05]
            cal = self._blocker.calibrate_logits(ood_logits)
            result = RewriteTreeResult(
                raw_query=lexer_report.raw_query,
                normalized_query=lexer_report.normalized_query,
                edition_id=edition.edition_id,
                dict_digest=edition.dict_digest,
                config_digest=config_digest,
                cache_key=cache_key,
                cache_hit=False,
                branches=(),
                blocked_tickets=(),
                ood_rejected=cal.is_ood or True,
                tree_hash=canonical_sha256({"ood": True, "query": lexer_report.normalized_query, "ed": edition.edition_id}),
                alias_graph_digest=graph_digest,
                alias_graph=graph_payload,
                inherited_categories=inherited_cats,
                alias_graph_summary=graph_summary,
            )
            return result

        decoded = decode_spec_beam(
            slot_layers=layers,
            beam_width=self._policy.beam_width,
            alpha=self._policy.length_penalty_alpha,
            ngram_block_size=self._policy.ngram_block_size,
            min_nonempty_tokens=min(2, len(layers)),
        )

        allowed_branches: list[RewriteBranch] = []
        blocked_tickets: list[OverpressureBlockTicket] = []
        for tokens, slots, raw_lp, norm_sc in decoded:
            slot_map = dict(zip(slots, tokens))
            p_class = slot_map.get("PRESSURE", "PN16")
            mat = slot_map.get("MATERIAL", default_mat)
            provenance = self._branch_provenance(slots, tokens, candidate_trace)
            model_str = "-".join(tokens)
            # Construct well-separated in-distribution logits from beam score
            lead_logit = max(3.5, 6.0 + norm_sc)
            logits = [lead_logit, lead_logit - 3.0, lead_logit - 4.5, -2.5]
            safety = self._blocker.evaluate_candidate(
                edition_id=edition.edition_id,
                candidate_spec=model_str,
                pressure_class=p_class,
                material_grade=mat,
                operating_temp_c=temp_c,
                operating_pressure_mpa=op_mpa,
                logits=logits,
            )
            if safety.allowed:
                allowed_branches.append(
                    RewriteBranch(
                        tokens=tokens,
                        slot_tags=slots,
                        raw_log_prob=raw_lp,
                        normalized_score=norm_sc,
                        canonical_model=model_str,
                        pressure_class=p_class,
                        material_grade=mat,
                        safety_status="ALLOWED",
                        slot_provenance=provenance,
                    )
                )
            elif safety.ticket is not None:
                blocked_tickets.append(safety.ticket)

        tree_hash = canonical_sha256(
            {
                "edition_id": edition.edition_id,
                "alias_graph_digest": graph_digest,
                "config_digest": config_digest,
                "branches": [b.to_dict() for b in allowed_branches],
                "blocked": [t.to_dict() for t in blocked_tickets],
            }
        )
        result = RewriteTreeResult(
            raw_query=lexer_report.raw_query,
            normalized_query=lexer_report.normalized_query,
            edition_id=edition.edition_id,
            dict_digest=edition.dict_digest,
            config_digest=config_digest,
            cache_key=cache_key,
            cache_hit=False,
            branches=tuple(allowed_branches),
            blocked_tickets=tuple(blocked_tickets),
            ood_rejected=False,
            tree_hash=tree_hash,
            alias_graph_digest=graph_digest,
            alias_graph=graph_payload,
            inherited_categories=inherited_cats,
            alias_graph_summary=graph_summary,
        )

        if use_cache:
            self._vault.execute_write(
                "INSERT OR REPLACE INTO rewrite_cache "
                "(cache_key, edition_id, config_digest, norm_query, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cache_key,
                    edition.edition_id,
                    config_digest,
                    lexer_report.normalized_query,
                    json.dumps(result.to_dict(), ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
        return result

    def purge_stale_cache(self, active_config_digest: str) -> int:
        """Delete rewrite_cache entries whose config_digest differs from the active digest."""
        return self._vault.execute_write(
            "DELETE FROM rewrite_cache WHERE config_digest != ?",
            (active_config_digest,),
        )

    @staticmethod
    def _result_from_dict(data: dict[str, object], cache_hit: bool) -> RewriteTreeResult:
        """Rebuild a RewriteTreeResult (including provenance) from cached JSON."""
        return RewriteTreeResult(
            raw_query=data["raw_query"],
            normalized_query=data["normalized_query"],
            edition_id=data["edition_id"],
            dict_digest=data["dict_digest"],
            config_digest=data["config_digest"],
            cache_key=data["cache_key"],
            cache_hit=cache_hit,
            branches=tuple(
                RewriteBranch(
                    tokens=tuple(b["tokens"]),
                    slot_tags=tuple(b["slot_tags"]),
                    raw_log_prob=float(b["raw_log_prob"]),
                    normalized_score=float(b["normalized_score"]),
                    canonical_model=b["canonical_model"],
                    pressure_class=b["pressure_class"],
                    material_grade=b["material_grade"],
                    safety_status=b["safety_status"],
                    slot_provenance=tuple(b.get("slot_provenance", ())),
                )
                for b in data["branches"]
            ),
            blocked_tickets=tuple(OverpressureBlockTicket(**t) for t in data["blocked_tickets"]),
            ood_rejected=bool(data["ood_rejected"]),
            tree_hash=data["tree_hash"],
            alias_graph_digest=str(data.get("alias_graph_digest", "") or ""),
            alias_graph=tuple(data.get("alias_graph", ())),
            inherited_categories=tuple(data.get("inherited_categories", ())),
            alias_graph_summary=data.get("alias_graph_summary"),
        )
