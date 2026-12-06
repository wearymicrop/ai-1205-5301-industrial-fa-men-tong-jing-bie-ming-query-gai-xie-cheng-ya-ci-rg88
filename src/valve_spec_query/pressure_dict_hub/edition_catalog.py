"""Catalog persistence, piecewise pressure interpolation, and UTC window arbitration."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from valve_spec_query.core.wal_vault import (
    ValveSpecError,
    WalVault,
    canonical_sha256,
    parse_utc_iso,
    utc_now_iso,
)
from valve_spec_query.flange_canon_map.contracts import AliasEdge
from valve_spec_query.flange_canon_map.edition_graph import (
    alias_graph_digest,
    materialize_effective_aliases,
    merge_baseline_edges,
)

from .contracts import EditionSnapshot, PressureRatingCurve, WindowOverlapConflict

SEED_RATINGS: tuple[PressureRatingCurve, ...] = (
    # GB/T PN16 WCB & CF8
    PressureRatingCurve("GB/T", "PN16", "MAT_WCB", 20.0, 1.60),
    PressureRatingCurve("GB/T", "PN16", "MAT_WCB", 120.0, 1.50),
    PressureRatingCurve("GB/T", "PN16", "MAT_WCB", 250.0, 1.30),
    PressureRatingCurve("GB/T", "PN16", "MAT_WCB", 350.0, 1.05),
    PressureRatingCurve("GB/T", "PN16", "MAT_CF8", 20.0, 1.60),
    PressureRatingCurve("GB/T", "PN16", "MAT_CF8", 200.0, 1.28),
    # GB/T PN25 WCB
    PressureRatingCurve("GB/T", "PN25", "MAT_WCB", 20.0, 2.50),
    PressureRatingCurve("GB/T", "PN25", "MAT_WCB", 120.0, 2.34),
    PressureRatingCurve("GB/T", "PN25", "MAT_WCB", 250.0, 2.02),
    PressureRatingCurve("GB/T", "PN25", "MAT_WCB", 350.0, 1.68),
    # GB/T PN40 WCB & CF8M
    PressureRatingCurve("GB/T", "PN40", "MAT_WCB", 20.0, 4.00),
    PressureRatingCurve("GB/T", "PN40", "MAT_WCB", 120.0, 3.74),
    PressureRatingCurve("GB/T", "PN40", "MAT_WCB", 250.0, 3.24),
    PressureRatingCurve("GB/T", "PN40", "MAT_WCB", 350.0, 2.68),
    PressureRatingCurve("GB/T", "PN40", "MAT_CF8M", 20.0, 4.00),
    PressureRatingCurve("GB/T", "PN40", "MAT_CF8M", 250.0, 3.10),
    # ASME Class150 -> PN20 nominal curve
    PressureRatingCurve("ASME", "Class150", "MAT_WCB", 20.0, 1.96),
    PressureRatingCurve("ASME", "Class150", "MAT_WCB", 120.0, 1.68),
    PressureRatingCurve("ASME", "Class150", "MAT_WCB", 250.0, 1.21),
    PressureRatingCurve("ASME", "Class150", "MAT_WCB", 350.0, 0.84),
    PressureRatingCurve("ASME", "PN20", "MAT_WCB", 20.0, 1.96),
    PressureRatingCurve("ASME", "PN20", "MAT_WCB", 120.0, 1.68),
    PressureRatingCurve("ASME", "PN20", "MAT_WCB", 250.0, 1.21),
    # ASME Class300 -> PN50 nominal curve
    PressureRatingCurve("ASME", "Class300", "MAT_WCB", 20.0, 5.11),
    PressureRatingCurve("ASME", "Class300", "MAT_WCB", 120.0, 4.65),
    PressureRatingCurve("ASME", "Class300", "MAT_WCB", 250.0, 4.19),
    PressureRatingCurve("ASME", "Class300", "MAT_WCB", 350.0, 3.69),
    PressureRatingCurve("ASME", "PN50", "MAT_WCB", 20.0, 5.11),
    PressureRatingCurve("ASME", "PN50", "MAT_WCB", 120.0, 4.65),
    PressureRatingCurve("ASME", "PN50", "MAT_WCB", 250.0, 4.19),
)


def compute_edition_digest(
    ratings: Sequence[PressureRatingCurve],
    aliases: Sequence[AliasEdge],
) -> str:
    """Compute canonical SHA-256 digest of ratings and effective alias rules."""
    payload = {
        "ratings": [
            (r.standard_code, r.pressure_class, r.material_grade, round(r.temp_c, 3), round(r.max_mpa, 4))
            for r in sorted(ratings, key=lambda x: (x.standard_code, x.pressure_class, x.material_grade, x.temp_c))
        ],
        "aliases": [
            (
                a.src_term,
                a.dst_term,
                a.category,
                a.standard_system,
                round(a.weight, 4),
                a.origin,
                a.source_edition_id,
            )
            for a in sorted(aliases, key=lambda x: (x.src_term, x.dst_term, x.category))
        ],
    }
    return canonical_sha256(payload)


def check_half_open_overlap(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> tuple[datetime, datetime] | None:
    """Check overlap between two half-open UTC intervals [start, end)."""
    if start_a >= end_a or start_b >= end_b:
        raise ValveSpecError(
            "INVALID_EFFECTIVE_WINDOW",
            "Effective window must satisfy effective_from < effective_to",
        )
    latest_start = max(start_a, start_b)
    earliest_end = min(end_a, end_b)
    if latest_start < earliest_end:
        return (latest_start, earliest_end)
    return None


def interpolate_allowable_mpa(
    curves: Sequence[PressureRatingCurve],
    pressure_class: str,
    material_grade: str,
    operating_temp_c: float,
) -> float | None:
    """Piecewise linear derating interpolation for allowable pressure (MPa) at operating_temp_c."""
    pts = sorted(
        (c for c in curves if c.pressure_class == pressure_class and c.material_grade == material_grade),
        key=lambda x: x.temp_c,
    )
    if not pts:
        # Fallback to WCB baseline for the same pressure class if exact alloy missing
        pts = sorted(
            (c for c in curves if c.pressure_class == pressure_class and c.material_grade == "MAT_WCB"),
            key=lambda x: x.temp_c,
        )
    if not pts:
        return None
    if operating_temp_c <= pts[0].temp_c:
        return pts[0].max_mpa
    if operating_temp_c >= pts[-1].temp_c:
        # Above maximum rated curve point: conservative steep derating or reject
        last = pts[-1]
        excess = operating_temp_c - last.temp_c
        return max(0.0, round(last.max_mpa - excess * 0.015, 4))
    for left, right in zip(pts, pts[1:]):
        if left.temp_c <= operating_temp_c <= right.temp_c:
            span = right.temp_c - left.temp_c
            if span <= 1e-9:
                return min(left.max_mpa, right.max_mpa)
            ratio = (operating_temp_c - left.temp_c) / span
            return round(left.max_mpa + ratio * (right.max_mpa - left.max_mpa), 4)
    return None


class PressureDictCatalog:
    """SQLite-backed pressure dictionary edition store and window conflict detector."""

    def __init__(self, vault: WalVault) -> None:
        self.vault = vault

    def register_edition(
        self,
        edition_id: str,
        namespace: str,
        version_num: int,
        effective_from: str,
        effective_to: str,
        ratings: Sequence[PressureRatingCurve],
        aliases: Sequence[AliasEdge],
        status: str = "DRAFT",
        notes: str = "",
    ) -> EditionSnapshot:
        """Persist a new pressure dictionary edition and validate UTC half-open window.

        The ``aliases`` argument holds the edition's *declared* rules only.  The
        effective alias graph is materialized against the currently ACTIVE edition
        of the same namespace and stored alongside the edition so that resolution
        and replay share one immutable graph.
        """
        start_dt = parse_utc_iso(effective_from)
        end_dt = parse_utc_iso(effective_to)
        if start_dt >= end_dt:
            raise ValveSpecError(
                "INVALID_EFFECTIVE_WINDOW",
                f"Edition {edition_id} has invalid window [{effective_from}, {effective_to})",
            )
        prior_effective, prior_edition_id = self._active_effective_aliases(namespace)
        # Persist the *declared* rules verbatim so promotion can recompose against
        # whatever edition is ACTIVE at cutover time.
        declared = tuple(
            AliasEdge(
                src_term=a.src_term,
                dst_term=a.dst_term,
                category=a.category,
                standard_system=a.standard_system,
                weight=a.weight,
                bidirectional=a.bidirectional,
                origin="declared",
                source_edition_id=edition_id,
                retract=a.retract,
            )
            for a in aliases
        )
        if prior_edition_id is None and not prior_effective:
            # First edition in the namespace: the built-in baseline is declared by
            # this edition (not "inherited" from a source that never existed).
            declared = merge_baseline_edges(declared)
        effective = materialize_effective_aliases(declared, prior_effective, edition_id, prior_edition_id)
        digest = compute_edition_digest(ratings, effective)
        graph_digest = alias_graph_digest(effective)
        now = utc_now_iso()
        with self.vault.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT edition_id FROM dict_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if existing is not None:
                conn.rollback()
                raise ValveSpecError("DUPLICATE_EDITION_ID", f"Edition {edition_id} already exists")
            conn.execute(
                "INSERT INTO dict_editions (edition_id, namespace, version_num, lock_version, status, "
                "effective_from, effective_to, dict_digest, alias_graph_digest, notes, created_at, updated_at) "
                "VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    edition_id,
                    namespace,
                    version_num,
                    status,
                    effective_from,
                    effective_to,
                    digest,
                    graph_digest,
                    notes,
                    now,
                    now,
                ),
            )
            for r in ratings:
                conn.execute(
                    "INSERT INTO pressure_ratings (edition_id, standard_code, pressure_class, material_grade, temp_c, max_mpa) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (edition_id, r.standard_code, r.pressure_class, r.material_grade, r.temp_c, r.max_mpa),
                )
            for a in declared:
                conn.execute(
                    "INSERT INTO alias_declared_rules (edition_id, src_term, dst_term, category, "
                    "standard_system, weight, bidirectional, retract) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        edition_id,
                        a.src_term,
                        a.dst_term,
                        a.category,
                        a.standard_system,
                        a.weight,
                        1 if a.bidirectional else 0,
                        1 if a.retract else 0,
                    ),
                )
            for a in effective:
                conn.execute(
                    "INSERT INTO alias_rules (edition_id, src_term, dst_term, category, standard_system, "
                    "weight, origin, source_edition_id, retract) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        edition_id,
                        a.src_term,
                        a.dst_term,
                        a.category,
                        a.standard_system,
                        a.weight,
                        a.origin,
                        a.source_edition_id,
                        1 if a.retract else 0,
                    ),
                )
            conn.commit()
        return self.load_edition(edition_id)

    def _active_effective_aliases(
        self,
        namespace: str,
    ) -> tuple[tuple[AliasEdge, ...], str | None]:
        """Return the effective alias graph of the current ACTIVE edition."""
        rows = self.vault.fetch_all(
            "SELECT edition_id FROM dict_editions WHERE namespace = ? AND status = 'ACTIVE' "
            "ORDER BY version_num DESC, edition_id DESC",
            (namespace,),
        )
        if not rows:
            return (), None
        parent = self.load_edition(str(rows[0]["edition_id"]))
        return self.graph_edges(parent), parent.edition_id

    @staticmethod
    def graph_edges(snapshot: EditionSnapshot) -> tuple[AliasEdge, ...]:
        """Return the effective graph stored for an edition (baseline fallback for legacy rows)."""
        return snapshot.aliases if snapshot.aliases else merge_baseline_edges(())

    def rematerialize_effective_aliases(
        self,
        edition_id: str,
        declared_aliases: Sequence[AliasEdge],
        prior_effective_aliases: Sequence[AliasEdge],
        prior_edition_id: str | None,
    ) -> tuple[AliasEdge, ...]:
        """Compose declared rules over a prior graph without persisting (for gating)."""
        return materialize_effective_aliases(declared_aliases, prior_effective_aliases, edition_id, prior_edition_id)


    def load_edition(self, edition_id: str) -> EditionSnapshot:
        """Load complete EditionSnapshot by ID."""
        row = self.vault.fetch_one(
            "SELECT * FROM dict_editions WHERE edition_id = ?",
            (edition_id,),
        )
        if row is None:
            raise ValveSpecError("EDITION_NOT_FOUND", f"Edition {edition_id} not found")
        rating_rows = self.vault.fetch_all(
            "SELECT standard_code, pressure_class, material_grade, temp_c, max_mpa "
            "FROM pressure_ratings WHERE edition_id = ? ORDER BY standard_code, pressure_class, material_grade, temp_c",
            (edition_id,),
        )
        alias_rows = self.vault.fetch_all(
            "SELECT src_term, dst_term, category, standard_system, weight, "
            "origin, source_edition_id, retract "
            "FROM alias_rules WHERE edition_id = ? ORDER BY category, src_term, dst_term",
            (edition_id,),
        )
        declared_rows = self.vault.fetch_all(
            "SELECT src_term, dst_term, category, standard_system, weight, bidirectional, retract "
            "FROM alias_declared_rules WHERE edition_id = ? ORDER BY category, src_term, dst_term",
            (edition_id,),
        )
        effective_aliases = tuple(
            AliasEdge(
                src_term=a["src_term"],
                dst_term=a["dst_term"],
                category=a["category"],
                standard_system=a["standard_system"],
                weight=float(a["weight"]),
                origin=str(a.get("origin") or "declared"),
                source_edition_id=a.get("source_edition_id"),
                retract=bool(a.get("retract")),
            )
            for a in alias_rows
        )
        if declared_rows:
            declared_aliases = tuple(
                AliasEdge(
                    src_term=a["src_term"],
                    dst_term=a["dst_term"],
                    category=a["category"],
                    standard_system=a["standard_system"],
                    weight=float(a["weight"]),
                    bidirectional=bool(a.get("bidirectional")),
                    origin="declared",
                    source_edition_id=edition_id,
                    retract=bool(a.get("retract")),
                )
                for a in declared_rows
            )
        elif effective_aliases:
            # Legacy editions stored only one alias set; treat it as declared so a
            # later promotion can still recompose correctly over the active graph.
            declared_aliases = tuple(
                AliasEdge(
                    src_term=a.src_term,
                    dst_term=a.dst_term,
                    category=a.category,
                    standard_system=a.standard_system,
                    weight=a.weight,
                    bidirectional=a.bidirectional,
                    origin="declared",
                    source_edition_id=edition_id,
                    retract=a.retract,
                )
                for a in effective_aliases
            )
        else:
            declared_aliases = ()
        return EditionSnapshot(
            edition_id=row["edition_id"],
            namespace=row["namespace"],
            version_num=int(row["version_num"]),
            lock_version=int(row["lock_version"]),
            status=row["status"],
            effective_from=row["effective_from"],
            effective_to=row["effective_to"],
            dict_digest=row["dict_digest"],
            alias_graph_digest=str(row.get("alias_graph_digest", "") or ""),
            ratings=tuple(PressureRatingCurve(**r) for r in rating_rows),
            aliases=effective_aliases,
            declared_aliases=declared_aliases,
        )

    def detect_window_overlaps(self, namespace: str, statuses: tuple[str, ...] = ("ACTIVE", "STAGED")) -> list[WindowOverlapConflict]:
        """Find any overlapping [effective_from, effective_to) intervals within namespace."""
        placeholders = ",".join("?" for _ in statuses)
        rows = self.vault.fetch_all(
            f"SELECT edition_id, namespace, effective_from, effective_to FROM dict_editions "
            f"WHERE namespace = ? AND status IN ({placeholders}) ORDER BY effective_from, edition_id",
            (namespace, *statuses),
        )
        conflicts: list[WindowOverlapConflict] = []
        for idx, left in enumerate(rows):
            l_start = parse_utc_iso(left["effective_from"])
            l_end = parse_utc_iso(left["effective_to"])
            for right in rows[idx + 1:]:
                r_start = parse_utc_iso(right["effective_from"])
                r_end = parse_utc_iso(right["effective_to"])
                overlap = check_half_open_overlap(l_start, l_end, r_start, r_end)
                if overlap is not None:
                    conflicts.append(
                        WindowOverlapConflict(
                            edition_a=left["edition_id"],
                            edition_b=right["edition_id"],
                            namespace=namespace,
                            overlap_start=overlap[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                            overlap_end=overlap[1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                        )
                    )
        return conflicts
