"""Measure and review presentation changes to retained public map works.

The ordinary publication continuity gate protects work identities and faculty
bindings. A seeded full-corpus refit can still move retained points or change
their semantic topic labels, so that separate surface needs its own review.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from .composite_region import (
    BLANK_TOPICS,
    COORDINATE_FIELDS,
    TOPIC_FIELDS,
    UNCLASSIFIED_TOPICS,
)
from .io import load_json

SCHEMA_VERSION = 1
RETAINED_EMBEDDING_DIMENSION = 768
REGION_PRESENTATION_FIELDS = (
    "map_region_audit_version",
    "map_region_outlier",
    "map_region_documented_override",
    "map_region_prior_eligible_override",
    "map_region_prior_excluded_override",
)
RETAINED_WORK_PRESENTATION_FIELDS = (
    "title",
    "authors",
    "year",
    "venue",
    "citation",
    "citation_count",
    "doi",
    "publication_type",
    "source_document_id",
    "source_verified_at",
    "collaboration_eligible",
    "display_contributors",
    "embedding",
    "map_eligible",
    "map_exclusion_reasons",
    "layout_version",
    "keyword_model_version",
    "topic_label_review_version",
    *COORDINATE_FIELDS,
    *TOPIC_FIELDS,
    *REGION_PRESENTATION_FIELDS,
)
RETAINED_POINT_PRESENTATION_FIELDS = (
    "title",
    "authors",
    "year",
    "venue",
    "citation_count",
    "doi",
    "publication_type",
    "source_document_id",
    "source_verified_at",
    "collaboration_eligible",
    "display_contributors",
    "source_url",
)
RETAINED_KEYWORD_PRESENTATION_FIELDS = (
    "label",
    "extracted_label",
    "label_reviewed",
    "level",
    "parent_keyword_id",
    "coordinates",
)
RETAINED_WORK_GROWTH_FIELDS = (
    "title_variants",
    "author_variants",
    "year_variants",
    "venue_variants",
    "citation_variants",
    "external_coauthors",
    "faculty",
    "department_titles",
    "school_titles",
    "person_ids",
    "memberships",
    "department_ids",
    "school_ids",
    "observation_ids",
    "author_pub_ids",
    "scholar_ids",
    "external_coauthor_ids",
    "source_urls",
    "source_types",
    "source_native_ids",
    "source_verification_urls",
    "context_evidence_urls",
)
RETAINED_POINT_GROWTH_FIELDS = (
    "faculty_ids",
    "department_ids",
    "school_ids",
    "external_coauthor_ids",
    "source_types",
    "source_native_ids",
    "source_verification_urls",
    "context_evidence_urls",
)

_VOLATILE_CANDIDATE_FIELDS = {*COORDINATE_FIELDS, "keyword_ids"}
_REVIEWABLE_POINT_FIELDS = {
    *_VOLATILE_CANDIDATE_FIELDS,
    "work_id",
    "authors",
    "citation_count",
    "collaboration_eligible",
    "context_evidence_urls",
    "department_ids",
    "display_contributors",
    "doi",
    "external_coauthor_ids",
    "faculty_ids",
    "observation_count",
    "publication_type",
    "reported_faculty_coauthors",
    "school_ids",
    "source_document_id",
    "source_native_ids",
    "source_types",
    "source_url",
    "source_verification_urls",
    "source_verified_at",
    "title",
    "venue",
    "year",
}


class PresentationDriftError(ValueError):
    """Material retained-work presentation drift lacks exact review."""

    def __init__(self, receipt: dict[str, Any], reason: str) -> None:
        self.receipt = receipt
        super().__init__(f"Presentation drift gate failed: {reason}")


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _retained_embedding(value: Any) -> tuple[float, ...]:
    """Compare published vectors exactly across Python and Parquet list forms."""

    if not isinstance(value, list) and hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list) or len(value) != RETAINED_EMBEDDING_DIMENSION:
        raise ValueError("Additive retained work has invalid embedding")
    if any(type(item) not in (int, float) or not math.isfinite(item) for item in value):
        raise ValueError("Additive retained work has invalid embedding")
    return tuple(value)


def _require_retained_list_growth(
    prior: Any, current: Any, *, work_id: str, field: str
) -> None:
    """Allow reviewed list additions while rejecting lost prior entries."""

    if not isinstance(current, list) and hasattr(current, "tolist"):
        current = current.tolist()
    if not isinstance(prior, list) or not isinstance(current, list):
        raise ValueError(f"Additive staged work lacks {field} list: {work_id}")
    if Counter(_digest(item) for item in prior) - Counter(
        _digest(item) for item in current
    ):
        raise ValueError(f"Additive staged work loses prior {field}: {work_id}")


def _require_retained_observation_count(
    prior: Any, current: Any, *, work_id: str
) -> None:
    if isinstance(prior, bool) or isinstance(current, bool):
        raise ValueError(
            f"Additive staged work has invalid observation count: {work_id}"
        )
    try:
        before = operator.index(prior)
        after = operator.index(current)
    except TypeError as error:
        raise ValueError(
            f"Additive staged work has invalid observation count: {work_id}"
        ) from error
    if after < before:
        raise ValueError(
            f"Additive staged work loses prior observation count: {work_id}"
        )


def _nonspatial_new_point_digest(
    points: Mapping[str, Mapping[str, Any]], added: list[str]
) -> str:
    """Bind reviewed new-work identity without binding an unused model refit."""

    rows: list[dict[str, Any]] = []
    for work_id in added:
        point = points[work_id]
        if (
            set(point) - _REVIEWABLE_POINT_FIELDS
            or {"work_id", "keyword_ids", *COORDINATE_FIELDS} - set(point)
            or point["work_id"] != work_id
        ):
            raise ValueError("Additive candidate has unexpected point metadata")
        rows.append(
            {
                key: point[key]
                for key in sorted(point)
                if key not in _VOLATILE_CANDIDATE_FIELDS
            }
        )
    return _digest({"projection": "new-nonspatial-v1", "points": rows})


def _indexed_points(
    artifact: Mapping[str, Any], label: str
) -> dict[str, Mapping[str, Any]]:
    rows = artifact.get("points")
    if not isinstance(rows, list):
        raise ValueError(f"{label} map lacks a point list")
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} map has a non-object point")
        work_id = str(row.get("work_id") or "")
        if not work_id or work_id in indexed:
            raise ValueError(f"{label} map has a missing or duplicate work ID")
        indexed[work_id] = row
    return indexed


def _keyword_labels(artifact: Mapping[str, Any], label: str) -> dict[str, str]:
    keywords = artifact.get("keywords")
    if not isinstance(keywords, list):
        raise ValueError(f"{label} map lacks a keyword catalog")
    indexed: dict[str, str] = {}
    for row in keywords:
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} keyword catalog has a non-object row")
        keyword_id = str(row.get("keyword_id") or "")
        text = str(row.get("label") or "").strip()
        if not keyword_id or not text or keyword_id in indexed:
            raise ValueError(f"{label} map has a missing or duplicate keyword label")
        indexed[keyword_id] = text
    return indexed


def _point_topics(
    point: Mapping[str, Any], labels: Mapping[str, str], label: str
) -> tuple[tuple[str, str], tuple[str, str]]:
    ids = point.get("keyword_ids")
    if not isinstance(ids, list) or len(ids) != 2:
        raise ValueError(f"{label} point lacks exactly two keyword IDs")
    result = []
    for value in ids:
        keyword_id = str(value or "")
        if keyword_id not in labels:
            raise ValueError(f"{label} point references an unknown keyword ID")
        result.append((keyword_id, labels[keyword_id]))
    return result[0], result[1]


def _coordinates(
    point: Mapping[str, Any], label: str
) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(point[field]) for field in ("x", "y", "tsne_x", "tsne_y"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} point has invalid map coordinates") from error
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} point has non-finite map coordinates")
    return values  # type: ignore[return-value]


def _quantile(sorted_values: list[float], proportion: float) -> float:
    return sorted_values[round((len(sorted_values) - 1) * proportion)]


def compare_presentation(
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    prior_revision: str,
    source_snapshot_sha256: str,
    parent_map_sha256: str,
    candidate_map_sha256: str,
) -> dict[str, Any]:
    """Return an exact-content-bound report for retained public work points."""

    old = _indexed_points(parent, "Parent")
    new = _indexed_points(candidate, "Candidate")
    old_labels = _keyword_labels(parent, "Parent")
    new_labels = _keyword_labels(candidate, "Candidate")
    retained = sorted(old.keys() & new.keys())
    if not retained:
        raise ValueError("Presentation drift comparison has no retained works")
    pca_distances: list[float] = []
    tsne_distances: list[float] = []
    coordinates_changed: list[tuple[Any, ...]] = []
    topic_ids_changed: list[tuple[Any, ...]] = []
    broad_changed: list[tuple[Any, ...]] = []
    detail_changed: list[tuple[Any, ...]] = []
    broad_transitions: Counter[tuple[str, str]] = Counter()
    detail_transitions: Counter[tuple[str, str]] = Counter()
    for work_id in retained:
        before, after = old[work_id], new[work_id]
        old_coords = _coordinates(before, "Parent")
        new_coords = _coordinates(after, "Candidate")
        pca_distances.append(math.dist(old_coords[:2], new_coords[:2]))
        tsne_distances.append(math.dist(old_coords[2:], new_coords[2:]))
        if old_coords != new_coords:
            coordinates_changed.append((work_id, old_coords, new_coords))
        old_topics = _point_topics(before, old_labels, "Parent")
        new_topics = _point_topics(after, new_labels, "Candidate")
        if tuple(topic[0] for topic in old_topics) != tuple(
            topic[0] for topic in new_topics
        ):
            topic_ids_changed.append((work_id, old_topics, new_topics))
        if old_topics[0][1] != new_topics[0][1]:
            broad_changed.append((work_id, old_topics[0][1], new_topics[0][1]))
            broad_transitions[(old_topics[0][1], new_topics[0][1])] += 1
        if old_topics[1][1] != new_topics[1][1]:
            detail_changed.append((work_id, old_topics[1][1], new_topics[1][1]))
            detail_transitions[(old_topics[1][1], new_topics[1][1])] += 1
    pca_distances.sort()
    tsne_distances.sort()
    region_before = {
        old_labels[_point_topics(old[work_id], old_labels, "Parent")[0][0]]
        for work_id in retained
    }
    region_after = {
        new_labels[_point_topics(new[work_id], new_labels, "Candidate")[0][0]]
        for work_id in retained
    }
    moved_over_0_1 = sum(distance > 0.1 for distance in tsne_distances)
    pca_moved_over_0_1 = sum(distance > 0.1 for distance in pca_distances)
    material_reasons = []
    # Topic IDs are URL facet identities, and even one incorrect retained label
    # is a visible attribution error. Counts remain in the report for review;
    # they are not safe pass thresholds for these semantic changes.
    if topic_ids_changed:
        material_reasons.append("retained_keyword_id_change")
    if broad_changed:
        material_reasons.append("broad_semantic_topic_churn")
    if detail_changed:
        material_reasons.append("detail_semantic_topic_churn")
    if moved_over_0_1 >= 100 or moved_over_0_1 / len(retained) >= 0.01:
        material_reasons.append("retained_point_movement")
    if pca_moved_over_0_1 >= 100 or pca_moved_over_0_1 / len(retained) >= 0.01:
        material_reasons.append("retained_pca_point_movement")
    if region_before != region_after:
        material_reasons.append("broad_region_name_change")
    report = {
        "schema_version": SCHEMA_VERSION,
        "prior_revision": prior_revision,
        "source_snapshot_sha256": source_snapshot_sha256,
        "parent_map_sha256": parent_map_sha256,
        "candidate_map_sha256": candidate_map_sha256,
        "point_counts": {
            "parent": len(old),
            "candidate": len(new),
            "retained": len(retained),
            "added": len(new.keys() - old.keys()),
            "removed": len(old.keys() - new.keys()),
        },
        "retained": {
            "coordinate_changes": len(coordinates_changed),
            "coordinate_changes_sha256": _digest(coordinates_changed),
            "topic_id_changes": len(topic_ids_changed),
            "topic_id_changes_sha256": _digest(topic_ids_changed),
            "broad_semantic_label_changes": len(broad_changed),
            "broad_semantic_changes_sha256": _digest(broad_changed),
            "detail_semantic_label_changes": len(detail_changed),
            "detail_semantic_changes_sha256": _digest(detail_changed),
            "pca_distance_median": _quantile(pca_distances, 0.5),
            "pca_distance_p95": _quantile(pca_distances, 0.95),
            "pca_distance_over_0_1": pca_moved_over_0_1,
            "tsne_distance_median": _quantile(tsne_distances, 0.5),
            "tsne_distance_p95": _quantile(tsne_distances, 0.95),
            "tsne_distance_p99": _quantile(tsne_distances, 0.99),
            "tsne_distance_max": tsne_distances[-1],
            "tsne_distance_over_0_1": moved_over_0_1,
            "new_broad_region_labels": sorted(region_after - region_before),
            "retired_broad_region_labels": sorted(region_before - region_after),
        },
        "top_broad_label_transitions": [
            {"from": before, "to": after, "works": count}
            for (before, after), count in broad_transitions.most_common(10)
        ],
        "top_detail_label_transitions": [
            {"from": before, "to": after, "works": count}
            for (before, after), count in detail_transitions.most_common(10)
        ],
        "material_reasons": material_reasons,
    }
    report["report_sha256"] = _digest(report)
    return report


def preserve_deletion_only_presentation(
    works: Any,
    prior_works: list[Mapping[str, Any]],
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> tuple[Any, dict[str, Any] | None]:
    """Keep parent placement/topics only for a strict public-point deletion.

    New public points need an explicit placement and topic policy, so this path
    never tries to combine parent coordinates with a newly fitted map.
    """

    old_points = _indexed_points(parent, "Parent")
    new_points = _indexed_points(candidate, "Candidate")
    if not new_points or not new_points.keys() < old_points.keys():
        return works, None
    labels = _keyword_labels(parent, "Parent")
    prior_by_id = {str(row["work_id"]): row for row in prior_works}
    if len(prior_by_id) != len(prior_works):
        raise ValueError("Deletion-only parent works contain duplicate IDs")
    if not old_points.keys() <= prior_by_id.keys():
        raise ValueError("Deletion-only parent map lacks matching works rows")
    if not set((*COORDINATE_FIELDS, *TOPIC_FIELDS)) <= set(works.columns):
        raise ValueError("Deletion-only candidate works lack presentation fields")
    current_ids = works["work_id"].astype(str)
    if current_ids.duplicated().any() or not new_points.keys() <= set(current_ids):
        raise ValueError("Deletion-only candidate works lack unique mapped IDs")
    output = works.copy()
    for index, work_id in current_ids.items():
        if work_id not in new_points:
            continue
        prior = prior_by_id[work_id]
        point = old_points[work_id]
        topics = _point_topics(point, labels, "Parent")
        if any(field not in prior for field in TOPIC_FIELDS):
            raise ValueError(f"Deletion-only parent work lacks topics: {work_id}")
        if (
            str(prior["keyword_id"]) != topics[0][0]
            or str(prior["detail_keyword_id"]) != topics[1][0]
            or str(prior["keyword"]) != topics[0][1]
            or str(prior["detail_keyword"]) != topics[1][1]
        ):
            raise ValueError(f"Deletion-only parent topic differs from map: {work_id}")
        for field, value in zip(
            COORDINATE_FIELDS, _coordinates(point, "Parent"), strict=True
        ):
            output.at[index, field] = value
        for field in TOPIC_FIELDS:
            output.at[index, field] = prior[field]
    return output, {
        "status": "parent_presentation_preserved_for_deletions",
        "parent_points": len(old_points),
        "retained_points": len(new_points),
        "removed_points": len(old_points) - len(new_points),
        "new_point_policy": "no_new_public_points_allowed",
    }


def reported_coauthor_evidence_changed(
    parent: Mapping[str, Any], candidate: Mapping[str, Any]
) -> bool:
    """Detect a report annotation delta without treating persistent reports as new."""

    old_points = _indexed_points(parent, "Parent")
    new_points = _indexed_points(candidate, "Candidate")
    return any(
        old_points.get(work_id, {}).get("reported_faculty_coauthors", [])
        != new_points.get(work_id, {}).get("reported_faculty_coauthors", [])
        for work_id in old_points.keys() | new_points.keys()
    )


def _report_addition_count(
    before: Mapping[str, Any], after: Mapping[str, Any], work_id: str
) -> int:
    old_reports = before.get("reported_faculty_coauthors", [])
    new_reports = after.get("reported_faculty_coauthors", [])
    if (
        not isinstance(old_reports, list)
        or not isinstance(new_reports, list)
        or any(not isinstance(item, Mapping) for item in (*old_reports, *new_reports))
    ):
        raise ValueError("Reported-only preservation has invalid report evidence")
    old_ids = [_digest(item) for item in old_reports]
    new_ids = [_digest(item) for item in new_reports]
    if (
        len(set(old_ids)) != len(old_ids)
        or len(set(new_ids)) != len(new_ids)
        or not set(old_ids) <= set(new_ids)
    ):
        raise ValueError(
            f"Reported-only preservation changed existing evidence: {work_id}"
        )
    return len(new_ids) - len(old_ids)


def preserve_additive_report_presentation(
    works: Any,
    prior_works: list[Mapping[str, Any]],
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    source_snapshot_sha256: str,
    parent_source_snapshot_sha256: str,
) -> tuple[Any, dict[str, Any]]:
    """Carry parent placement only for added coauthor evidence on identical works.

    The pinned raw source and every nonpresentation public point field must be
    unchanged. This avoids an unrelated full-corpus refit while leaving the
    ordinary presentation-drift check in place for the final artifact.
    """

    if source_snapshot_sha256 != parent_source_snapshot_sha256:
        raise ValueError("Reported-only preservation requires the pinned parent source")
    old_points = _indexed_points(parent, "Parent")
    new_points = _indexed_points(candidate, "Candidate")
    if not old_points or old_points.keys() != new_points.keys():
        raise ValueError(
            "Reported-only preservation requires identical public work IDs"
        )
    presentation_keys = {
        *COORDINATE_FIELDS,
        "keyword_ids",
        "reported_faculty_coauthors",
    }
    added_reports = 0
    for work_id in sorted(old_points):
        before, after = old_points[work_id], new_points[work_id]
        added_reports += _report_addition_count(before, after, work_id)
        if {
            key: value for key, value in before.items() if key not in presentation_keys
        } != {
            key: value for key, value in after.items() if key not in presentation_keys
        }:
            raise ValueError(
                f"Reported-only preservation changed public work content: {work_id}"
            )
    if added_reports == 0:
        raise ValueError("Reported-only preservation has no new coauthor evidence")

    labels = _keyword_labels(parent, "Parent")
    prior_by_id = {str(row["work_id"]): row for row in prior_works}
    if (
        len(prior_by_id) != len(prior_works)
        or not old_points.keys() <= prior_by_id.keys()
    ):
        raise ValueError("Reported-only parent works lack unique public IDs")
    if not set((*COORDINATE_FIELDS, *TOPIC_FIELDS)) <= set(works.columns):
        raise ValueError("Reported-only candidate works lack presentation fields")
    current_ids = works["work_id"].astype(str)
    if current_ids.duplicated().any() or not old_points.keys() <= set(current_ids):
        raise ValueError("Reported-only candidate works lack unique public IDs")
    output = works.copy()
    for index, work_id in current_ids.items():
        if work_id not in old_points:
            continue
        prior = prior_by_id[work_id]
        point = old_points[work_id]
        topics = _point_topics(point, labels, "Parent")
        if any(field not in prior for field in TOPIC_FIELDS):
            raise ValueError(f"Reported-only parent work lacks topics: {work_id}")
        if (
            str(prior["keyword_id"]) != topics[0][0]
            or str(prior["detail_keyword_id"]) != topics[1][0]
            or str(prior["keyword"]) != topics[0][1]
            or str(prior["detail_keyword"]) != topics[1][1]
        ):
            raise ValueError(f"Reported-only parent topic differs from map: {work_id}")
        for field, value in zip(
            COORDINATE_FIELDS, _coordinates(point, "Parent"), strict=True
        ):
            output.at[index, field] = value
        for field in TOPIC_FIELDS:
            output.at[index, field] = prior[field]
    return output, {
        "status": "parent_presentation_preserved_for_additive_coauthor_evidence",
        "parent_points": len(old_points),
        "retained_points": len(new_points),
        "added_reported_coauthors": added_reports,
        "source_snapshot_sha256": source_snapshot_sha256,
        "new_point_policy": "no_public_point_changes_allowed",
    }


def preserve_reviewed_additive_presentation(
    works: Any,
    prior_works: list[Mapping[str, Any]],
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    prior_revision: str,
    source_snapshot_sha256: str,
    selected_ids_sha256: str,
    parent_map_sha256: str,
    reported_coauthor_source_sha256: str,
    parent_raw_source_sha256: str | None = None,
    review_path: Path | None,
    public_profiles: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Freeze retained points and require an exact review for every new point.

    The candidate refit supplies only a proposal. New points receive reviewed,
    finite placement or remain in the source dataset with a map hold. They never
    inherit refitted topic labels: mapped additions are explicitly unclassified.
    """

    parent_points = _indexed_points(parent, "Parent")
    candidate_points = _indexed_points(candidate, "Candidate")
    if not parent_points.keys() <= candidate_points.keys():
        raise ValueError("Additive presentation cannot remove parent map points")
    added = sorted(candidate_points.keys() - parent_points.keys())
    if not re.fullmatch(r"[0-9a-f]{64}", reported_coauthor_source_sha256):
        raise ValueError("Additive review lacks exact reported coauthor source SHA")
    report_changes = {}
    for work_id in parent_points:
        prior_report = parent_points[work_id].get("reported_faculty_coauthors", [])
        candidate_report = candidate_points[work_id].get(
            "reported_faculty_coauthors", []
        )
        if prior_report == candidate_report:
            continue
        if (
            not isinstance(parent_raw_source_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", parent_raw_source_sha256)
            or parent_raw_source_sha256 != source_snapshot_sha256
            or added
        ):
            raise ValueError(
                f"Additive candidate changes retained reported coauthors: {work_id}"
            )
        if not _report_addition_count(
            parent_points[work_id], candidate_points[work_id], work_id
        ):
            raise ValueError("Reported-only preservation requires an actual addition")
        report_changes[work_id] = _digest(candidate_report)
    parent_labels = _keyword_labels(parent, "Parent")
    for field in (
        "quality_assessment_version",
        "keyword_model_version",
        "topic_label_review_version",
        "region_audit_version",
        "layout_version",
    ):
        if parent.get(field) != candidate.get(field):
            raise ValueError(f"Additive parent/candidate {field} differs")
    parent_catalog = {str(item["keyword_id"]): item for item in parent["keywords"]}
    for topic_id, expected in (
        (
            UNCLASSIFIED_TOPICS["keyword_id"],
            {
                "label": UNCLASSIFIED_TOPICS["keyword"],
                "extracted_label": UNCLASSIFIED_TOPICS["keyword_extracted"],
                "label_reviewed": UNCLASSIFIED_TOPICS["keyword_label_reviewed"],
                "level": 0,
                "parent_keyword_id": None,
            },
        ),
        (
            UNCLASSIFIED_TOPICS["detail_keyword_id"],
            {
                "label": UNCLASSIFIED_TOPICS["detail_keyword"],
                "extracted_label": UNCLASSIFIED_TOPICS["detail_keyword_extracted"],
                "label_reviewed": UNCLASSIFIED_TOPICS["detail_keyword_label_reviewed"],
                "level": 1,
                "parent_keyword_id": UNCLASSIFIED_TOPICS["keyword_id"],
            },
        ),
    ):
        if topic_id in parent_catalog and any(
            parent_catalog[topic_id].get(field) != value
            for field, value in expected.items()
        ):
            raise ValueError(f"Unclassified topic ID collides with parent: {topic_id}")

    prior_by_id = {str(row["work_id"]): row for row in prior_works}
    if len(prior_by_id) != len(prior_works):
        raise ValueError("Additive parent works contain duplicate IDs")
    if not parent_points.keys() <= prior_by_id.keys():
        raise ValueError("Additive parent map lacks matching works rows")
    if set(added) & prior_by_id.keys():
        raise ValueError(
            "Previously excluded parent work needs separate promotion review"
        )
    required_columns = {"work_id", *RETAINED_WORK_PRESENTATION_FIELDS}
    if not required_columns <= set(works.columns):
        raise ValueError("Additive candidate works lack placement or topic fields")
    current_ids = works["work_id"].astype(str)
    if current_ids.duplicated().any() or not candidate_points.keys() <= set(
        current_ids
    ):
        raise ValueError("Additive candidate works lack unique mapped IDs")
    if not prior_by_id.keys() <= set(current_ids):
        raise ValueError("Additive candidate drops prior work IDs")
    # Binding-only additions have no new canonical work to place. An empty
    # placement review is valid only when the entire work-ID set is unchanged;
    # new off-map works still require a separate reviewed placement decision.
    if not added and set(current_ids) != set(prior_by_id):
        raise ValueError("Additive presentation review has no new map points")

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "new_point_placement_review_required",
        "prior_revision": prior_revision,
        "source_snapshot_sha256": source_snapshot_sha256,
        "selected_ids_sha256": selected_ids_sha256,
        "parent_map_sha256": parent_map_sha256,
        "candidate_map_content_sha256": _nonspatial_new_point_digest(
            candidate_points, added
        ),
        "new_work_ids_sha256": _digest(added),
        "reported_coauthor_source_sha256": reported_coauthor_source_sha256,
        "new_point_count": len(added),
        "retained_point_count": len(parent_points.keys() & candidate_points.keys()),
    }
    if review_path is None:
        raise PresentationDriftError(receipt, "new points lack reviewed placement")
    try:
        review_bytes = review_path.read_bytes()
        review = json.loads(review_bytes.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise PresentationDriftError(
            receipt, "placement review cannot be read"
        ) from error
    binding = {
        "schema_version": SCHEMA_VERSION,
        "decision": "freeze_retained_review_new",
        "prior_revision": prior_revision,
        "source_snapshot_sha256": source_snapshot_sha256,
        "selected_ids_sha256": selected_ids_sha256,
        "parent_map_sha256": parent_map_sha256,
        "candidate_map_content_sha256": receipt["candidate_map_content_sha256"],
        "new_work_ids_sha256": receipt["new_work_ids_sha256"],
        "reported_coauthor_source_sha256": reported_coauthor_source_sha256,
    }
    if not isinstance(review, Mapping) or set(review) != {
        *binding,
        "reviewed_at",
        "new_points",
    }:
        raise PresentationDriftError(receipt, "placement review schema is invalid")
    if any(review.get(key) != value for key, value in binding.items()):
        raise PresentationDriftError(receipt, "placement review is stale or mismatched")
    try:
        date.fromisoformat(str(review.get("reviewed_at") or ""))
    except ValueError as error:
        raise PresentationDriftError(
            receipt, "placement review date is invalid"
        ) from error
    decisions = review.get("new_points")
    if not isinstance(decisions, list) or len(decisions) != len(added):
        raise PresentationDriftError(
            receipt, "placement decisions must cover every new point"
        )
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in decisions:
        if not isinstance(item, Mapping) or set(item) != {
            "work_id",
            "decision",
            "coordinates",
            "rationale",
        }:
            raise PresentationDriftError(receipt, "placement row schema is invalid")
        work_id = str(item["work_id"])
        if work_id in by_id or work_id not in added:
            raise PresentationDriftError(
                receipt, "placement work ID repeats or is unexpected"
            )
        decision = item["decision"]
        if decision not in ("place_unclassified", "hold_pending_placement"):
            raise PresentationDriftError(receipt, "placement decision is invalid")
        if len(str(item["rationale"] or "").strip()) < 20:
            raise PresentationDriftError(receipt, "placement rationale is too short")
        if decision == "hold_pending_placement":
            if item["coordinates"] is not None:
                raise PresentationDriftError(receipt, "held placement has coordinates")
        elif not isinstance(item["coordinates"], Mapping) or set(
            item["coordinates"]
        ) != set(COORDINATE_FIELDS):
            raise PresentationDriftError(receipt, "placed point lacks four coordinates")
        else:
            for field in COORDINATE_FIELDS:
                try:
                    value = float(item["coordinates"][field])
                except (TypeError, ValueError) as error:
                    raise PresentationDriftError(
                        receipt, "placement coordinate is invalid"
                    ) from error
                if not math.isfinite(value) or not -1.0 <= value <= 1.0:
                    raise PresentationDriftError(
                        receipt, "placement coordinate is not finite normalized"
                    )
                if round(value, 7) != value:
                    raise PresentationDriftError(
                        receipt, "placement coordinate exceeds map precision"
                    )
        by_id[work_id] = item
    output = works.copy()
    retained = parent_points.keys() & candidate_points.keys()
    excluded_new_reasons: dict[str, list[str]] = {}
    retained_blank_source_url_work_ids: list[str] = []
    for index, work_id in current_ids.items():
        if work_id in prior_by_id:
            prior = prior_by_id[work_id]
            if work_id not in retained and bool(
                output.at[index, "map_eligible"]
            ) != bool(prior.get("map_eligible")):
                raise ValueError(
                    f"Additive off-map work changes map eligibility: {work_id}"
                )
            missing = set(RETAINED_WORK_PRESENTATION_FIELDS) - set(prior)
            if missing:
                raise ValueError(
                    f"Additive parent work lacks presentation fields: {work_id}: "
                    f"{sorted(missing)}"
                )
            # A newly bound observation can carry reviewed metadata without
            # rewriting the already published canonical work or its vector.
            # Binding and provenance lists remain eligible for reviewed growth.
            for field in RETAINED_WORK_PRESENTATION_FIELDS:
                output.at[index, field] = prior[field]
        if work_id in retained:
            prior = prior_by_id[work_id]
            point = parent_points[work_id]
            topics = _point_topics(point, parent_labels, "Parent")
            for position, prefix in enumerate(("keyword", "detail_keyword")):
                topic_id = topics[position][0]
                metadata = parent_catalog[topic_id]
                if (
                    str(prior[f"{prefix}_id"]) != topic_id
                    or str(prior[prefix]) != metadata["label"]
                    or str(prior[f"{prefix}_extracted"]) != metadata["extracted_label"]
                    or bool(prior[f"{prefix}_label_reviewed"])
                    != bool(metadata["label_reviewed"])
                ):
                    raise ValueError(
                        f"Additive parent topic differs from map: {work_id}"
                    )
            for field, value in zip(
                COORDINATE_FIELDS, _coordinates(point, "Parent"), strict=True
            ):
                output.at[index, field] = value
            for field in TOPIC_FIELDS:
                output.at[index, field] = prior[field]
            # The map displays the first work source URL. A new faculty
            # observation can sort ahead of the original source without
            # invalidating it, so keep the retained point's display link.
            parent_url = str(point.get("source_url") or "")
            if "source_urls" not in output.columns:
                raise ValueError(
                    f"Additive retained map source URL lacks provenance: {work_id}"
                )
            raw_urls = output.at[index, "source_urls"]
            if not isinstance(raw_urls, list):
                raise ValueError(
                    f"Additive retained work lacks source URL list: {work_id}"
                )
            source_urls = [str(url) for url in raw_urls if str(url)]
            if parent_url and parent_url not in source_urls:
                raise ValueError(
                    f"Additive retained map source URL lacks provenance: {work_id}"
                )
            if not parent_url and (source_urls or prior.get("source_urls")):
                # A published point may already have a blank display link
                # while its parent work has source provenance. Keep that
                # exact inherited state when neither its URLs nor its
                # observation bindings changed. New provenance still needs
                # the selected-citation binding review below.
                prior_urls = prior.get("source_urls")
                if not {
                    "author_pub_ids",
                    "observation_ids",
                    "observation_count",
                } <= set(output.columns):
                    raise ValueError(
                        "Additive retained blank map source URL needs review: "
                        f"{work_id}"
                    )
                prior_pub_ids = prior.get("author_pub_ids")
                current_pub_ids = output.at[index, "author_pub_ids"]
                prior_observation_ids = prior.get("observation_ids")
                current_observation_ids = output.at[index, "observation_ids"]
                if prior_urls != []:
                    if (
                        not isinstance(prior_urls, list)
                        or not prior_urls
                        or any(
                            not isinstance(url, str) or not url for url in prior_urls
                        )
                        or len(prior_urls) != len(set(prior_urls))
                        or raw_urls != prior_urls
                        or not isinstance(prior_pub_ids, list)
                        or not prior_pub_ids
                        or len(prior_pub_ids) != len(set(prior_pub_ids))
                        or current_pub_ids != prior_pub_ids
                        or not isinstance(prior_observation_ids, list)
                        or len(prior_observation_ids) != len(set(prior_observation_ids))
                        or current_observation_ids != prior_observation_ids
                        or output.at[index, "observation_count"]
                        != prior["observation_count"]
                        or prior["observation_count"] != len(prior_pub_ids)
                        or str(candidate_points[work_id].get("source_url") or "")
                        != prior_urls[0]
                        or public_profiles is None
                        or not {"work_id", "author_pub_id", "source_url"}
                        <= set(public_profiles.columns)
                    ):
                        raise ValueError(
                            "Additive retained blank map source URL needs review: "
                            f"{work_id}"
                        )
                    bound = public_profiles.loc[
                        public_profiles["work_id"].astype(str).eq(work_id)
                    ]
                    if (
                        len(bound) != prior["observation_count"]
                        or set(bound["author_pub_id"].astype(str)) != set(prior_pub_ids)
                        or {str(url) for url in bound["source_url"] if str(url)}
                        != set(prior_urls)
                    ):
                        raise ValueError(
                            "Additive retained blank map source URL needs review: "
                            f"{work_id}"
                        )
                    retained_blank_source_url_work_ids.append(work_id)
                    continue
                # An exact new observation may add source provenance to a work
                # whose published map link was blank. Bind the new URLs to
                # selected observations before preserving the blank display.
                if (
                    not isinstance(prior_pub_ids, list)
                    or not isinstance(current_pub_ids, list)
                    or not isinstance(prior_observation_ids, list)
                    or not isinstance(current_observation_ids, list)
                    or len(prior_pub_ids) != len(set(prior_pub_ids))
                    or len(current_pub_ids) != len(set(current_pub_ids))
                    or len(prior_observation_ids) != len(set(prior_observation_ids))
                    or len(current_observation_ids) != len(set(current_observation_ids))
                    or not set(prior_pub_ids) <= set(current_pub_ids)
                    or not set(current_pub_ids) - set(prior_pub_ids)
                    or not set(prior_observation_ids) <= set(current_observation_ids)
                    or len(set(current_observation_ids) - set(prior_observation_ids))
                    != len(set(current_pub_ids) - set(prior_pub_ids))
                    or output.at[index, "observation_count"]
                    != prior["observation_count"]
                    + len(set(current_pub_ids) - set(prior_pub_ids))
                    or public_profiles is None
                    or not {"work_id", "author_pub_id", "source_url"}
                    <= set(public_profiles.columns)
                ):
                    raise ValueError(
                        "Additive retained blank map source URL needs review: "
                        f"{work_id}"
                    )
                added_pub_ids = set(current_pub_ids) - set(prior_pub_ids)
                bound = public_profiles.loc[
                    public_profiles["work_id"].astype(str).eq(work_id)
                    & public_profiles["author_pub_id"].astype(str).isin(added_pub_ids)
                ]
                bound_urls = [str(url) for url in bound["source_url"]]
                if (
                    len(bound) != len(added_pub_ids)
                    or set(bound["author_pub_id"].astype(str)) != added_pub_ids
                    or not all(bound_urls)
                    or len(source_urls) != len(set(source_urls))
                    or set(bound_urls) != set(source_urls)
                ):
                    raise ValueError(
                        "Additive retained blank map source URL lacks exact new "
                        f"citation provenance: {work_id}"
                    )
                retained_blank_source_url_work_ids.append(work_id)
            if parent_url:
                output.at[index, "source_urls"] = [
                    parent_url,
                    *(url for url in source_urls if url != parent_url),
                ]
        elif work_id in prior_by_id:
            # A parent work can be absent from the spatial map while still
            # exposing coordinates and topic fields in the public works table.
            # Preserve that public metadata too; a corpus refit has no review
            # authority to move or relabel an existing off-map work.
            prior = prior_by_id[work_id]
            for field in (*COORDINATE_FIELDS, *TOPIC_FIELDS):
                output.at[index, field] = prior[field]
        elif work_id in by_id:
            decision = by_id[work_id]
            if decision["decision"] == "hold_pending_placement":
                output.at[index, "map_eligible"] = False
                reasons = list(output.at[index, "map_exclusion_reasons"] or [])
                output.at[index, "map_exclusion_reasons"] = list(
                    dict.fromkeys([*reasons, "pending_placement_review"])
                )
                # Candidate refits are unreviewed spatial placements. Holding a
                # work must remove those coordinates from the public works
                # table as well as excluding the work from the map artifact.
                for field in COORDINATE_FIELDS:
                    output.at[index, field] = None
                for field, value in BLANK_TOPICS.items():
                    output.at[index, field] = value
            else:
                for field in COORDINATE_FIELDS:
                    output.at[index, field] = float(decision["coordinates"][field])
                for field, value in UNCLASSIFIED_TOPICS.items():
                    output.at[index, field] = value
        else:
            # A selected observation can create a new canonical work that the
            # region or quality gate excludes before placement review. Its
            # fitted coordinates and topic labels are still unreviewed public
            # metadata, even though it never appears as a spatial map point.
            reasons = output.at[index, "map_exclusion_reasons"]
            if (
                bool(output.at[index, "map_eligible"])
                or not isinstance(reasons, list)
                or not reasons
                or any(not isinstance(reason, str) or not reason for reason in reasons)
                or "pending_placement_review" in reasons
            ):
                raise ValueError(
                    f"Additive new off-map work lacks a separate exclusion: {work_id}"
                )
            excluded_new_reasons[work_id] = list(reasons)
            for field in COORDINATE_FIELDS:
                output.at[index, field] = None
            for field, value in BLANK_TOPICS.items():
                output.at[index, field] = value
    if report_changes:
        receipt["reported_only_annotation_digests"] = report_changes
    receipt["status"] = "parent_frozen_new_points_reviewed"
    receipt["placed_new_points"] = sum(
        decision["decision"] == "place_unclassified" for decision in by_id.values()
    )
    receipt["held_new_points"] = len(by_id) - receipt["placed_new_points"]
    receipt["placed_new_work_ids"] = sorted(
        work_id
        for work_id, item in by_id.items()
        if item["decision"] == "place_unclassified"
    )
    receipt["held_new_work_ids"] = sorted(
        work_id
        for work_id, item in by_id.items()
        if item["decision"] == "hold_pending_placement"
    )
    receipt["excluded_new_work_reasons"] = dict(sorted(excluded_new_reasons.items()))
    receipt["retained_blank_source_url_work_ids"] = sorted(
        retained_blank_source_url_work_ids
    )
    receipt["placed_new_coordinates_sha256"] = _digest(
        [
            (
                work_id,
                [
                    float(by_id[work_id]["coordinates"][field])
                    for field in COORDINATE_FIELDS
                ],
            )
            for work_id in receipt["placed_new_work_ids"]
        ]
    )
    receipt["review_sha256"] = hashlib.sha256(review_bytes).hexdigest()
    return output, receipt


def preserve_reviewed_blank_map_source_urls(
    artifact: Mapping[str, Any],
    parent: Mapping[str, Any],
    reviewed_work_ids: Sequence[str],
) -> dict[str, Any]:
    """Retain blank display links for exact source-bound work provenance growth."""

    if (
        not isinstance(reviewed_work_ids, list)
        or any(
            not isinstance(work_id, str) or not work_id for work_id in reviewed_work_ids
        )
        or len(reviewed_work_ids) != len(set(reviewed_work_ids))
    ):
        raise ValueError("Retained blank map source URL review IDs are invalid")
    if not reviewed_work_ids:
        return dict(artifact)
    parent_points = _indexed_points(parent, "Parent")
    current_points = _indexed_points(artifact, "Candidate")
    for work_id in reviewed_work_ids:
        if (
            work_id not in parent_points
            or work_id not in current_points
            or str(parent_points[work_id].get("source_url") or "")
            or not str(current_points[work_id].get("source_url") or "")
        ):
            raise ValueError(
                "Retained blank map source URL review differs from exact parent: "
                f"{work_id}"
            )
    reviewed = set(reviewed_work_ids)
    output = dict(artifact)
    output["points"] = [
        {**point, "source_url": ""} if point["work_id"] in reviewed else point
        for point in artifact["points"]
    ]
    return output


def require_held_additive_staged_works(
    staged_path: Path, receipt: Mapping[str, Any]
) -> None:
    """Reject held work placements leaking through the staged public Parquet."""

    held = set(receipt["held_new_work_ids"])
    if not held:
        return
    import pyarrow.parquet as parquet

    fields = [
        "work_id",
        "map_eligible",
        "map_exclusion_reasons",
        *COORDINATE_FIELDS,
        *TOPIC_FIELDS,
    ]
    staged = parquet.read_table(staged_path, columns=fields).to_pylist()
    rows = [row for row in staged if str(row["work_id"]) in held]
    if len(rows) != len(held) or {str(row["work_id"]) for row in rows} != held:
        raise ValueError("Additive staged works lack unique held work IDs")
    for row in rows:
        if row["map_eligible"] is not False or (
            "pending_placement_review" not in row["map_exclusion_reasons"]
        ):
            raise ValueError("Additive staged held work lacks placement hold")
        if any(row[field] is not None for field in COORDINATE_FIELDS):
            raise ValueError("Additive staged held work leaks coordinates")
        if any(row[field] != value for field, value in BLANK_TOPICS.items()):
            raise ValueError("Additive staged held work leaks topic labels")


def require_excluded_additive_staged_works(
    staged_path: Path, receipt: Mapping[str, Any]
) -> None:
    """Reject unreviewed placement metadata for newly excluded off-map works."""

    expected = receipt.get("excluded_new_work_reasons")
    if not isinstance(expected, Mapping):
        raise ValueError("Additive excluded new-work receipt is missing")
    if not expected:
        return
    import pyarrow.parquet as parquet

    fields = [
        "work_id",
        "map_eligible",
        "map_exclusion_reasons",
        *COORDINATE_FIELDS,
        *TOPIC_FIELDS,
    ]
    staged = parquet.read_table(staged_path, columns=fields).to_pylist()
    rows = [row for row in staged if str(row["work_id"]) in expected]
    if len(rows) != len(expected) or {str(row["work_id"]) for row in rows} != set(
        expected
    ):
        raise ValueError("Additive staged works lack unique excluded new work IDs")
    for row in rows:
        if (
            row["map_eligible"] is not False
            or row["map_exclusion_reasons"] != expected[str(row["work_id"])]
        ):
            raise ValueError("Additive staged excluded new work changes exclusion")
        if any(row[field] is not None for field in COORDINATE_FIELDS):
            raise ValueError("Additive staged excluded new work leaks coordinates")
        if any(row[field] != value for field, value in BLANK_TOPICS.items()):
            raise ValueError("Additive staged excluded new work leaks topic labels")


def require_preserved_additive_staged_works(
    staged_path: Path, prior_works: Sequence[Mapping[str, Any]]
) -> None:
    """Reject any staged Parquet change to a prior work's public presentation."""

    if not prior_works:
        return
    import pandas
    import pyarrow.parquet as parquet

    fields = (
        "work_id",
        *RETAINED_WORK_PRESENTATION_FIELDS,
        *RETAINED_WORK_GROWTH_FIELDS,
        "observation_count",
    )
    if any(not set(fields) <= set(row) for row in prior_works):
        raise ValueError("Additive parent works lack presentation fields")
    before = pandas.DataFrame(prior_works)
    if not set(fields) <= set(parquet.ParquetFile(staged_path).schema_arrow.names):
        raise ValueError("Additive staged works lack presentation fields")
    after = pandas.read_parquet(staged_path, columns=list(fields))

    # pandas represents Parquet list columns as arrays, while the pinned
    # parent's Arrow rows arrive as Python lists. Normalize only that physical
    # representation; malformed or missing exclusion lists still fail closed.
    def exclusion_list(value: Any) -> list[str]:
        if not isinstance(value, list) and hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, list):
            raise ValueError("Additive staged works lack exclusion reasons")
        return value

    before["map_exclusion_reasons"] = before["map_exclusion_reasons"].map(
        exclusion_list
    )
    after["map_exclusion_reasons"] = after["map_exclusion_reasons"].map(exclusion_list)
    before = before[list(fields)].set_index("work_id")
    after = after.set_index("work_id")
    if (
        not before.index.is_unique
        or not after.index.is_unique
        or not before.index.isin(after.index).all()
    ):
        raise ValueError("Additive staged works lose or duplicate prior work IDs")
    prior_ids = before.index
    protected = [
        field for field in RETAINED_WORK_PRESENTATION_FIELDS if field != "embedding"
    ]
    if (
        not before[protected]
        .sort_index()
        .equals(after.loc[prior_ids, protected].sort_index())
    ):
        raise ValueError("Additive staged works change prior presentation")
    # Compare one vector at a time: the live parent has tens of thousands of
    # 768-dimensional vectors, and materializing tuple-valued Series twice
    # would duplicate the entire corpus in memory.
    for work_id in prior_ids:
        if _retained_embedding(before.at[work_id, "embedding"]) != (
            _retained_embedding(after.at[work_id, "embedding"])
        ):
            raise ValueError("Additive staged works change prior presentation")
    for work_id in prior_ids:
        for field in RETAINED_WORK_GROWTH_FIELDS:
            _require_retained_list_growth(
                before.at[work_id, field],
                after.at[work_id, field],
                work_id=str(work_id),
                field=field,
            )
        _require_retained_observation_count(
            before.at[work_id, "observation_count"],
            after.at[work_id, "observation_count"],
            work_id=str(work_id),
        )


def require_preserved_additive_artifact(
    parent: Mapping[str, Any],
    staged: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> None:
    """Reject any staged map that loses a parent point or changes its presentation."""

    old = _indexed_points(parent, "Parent")
    new = _indexed_points(staged, "Staged")
    if not old.keys() <= new.keys():
        raise ValueError("Additive staged map loses parent points")
    placed = set(receipt["placed_new_work_ids"])
    held = set(receipt["held_new_work_ids"])
    if placed & held or new.keys() - old.keys() != placed or held & new.keys():
        raise ValueError("Additive staged map differs from reviewed new work IDs")
    report_digests = receipt.get("reported_only_annotation_digests", {})
    if report_digests and (
        not isinstance(report_digests, Mapping)
        or placed
        or held
        or old.keys() != new.keys()
        or set(report_digests) - old.keys()
    ):
        raise ValueError("Reported-only staged work set changed")
    old_catalog = {str(item["keyword_id"]): item for item in parent["keywords"]}
    new_catalog = {str(item["keyword_id"]): item for item in staged["keywords"]}
    if not old_catalog.keys() <= new_catalog.keys():
        raise ValueError("Additive staged map loses parent keyword IDs")
    for topic_id, old_metadata in old_catalog.items():
        new_metadata = new_catalog[topic_id]
        for field in RETAINED_KEYWORD_PRESENTATION_FIELDS:
            if field not in old_metadata or field not in new_metadata:
                raise ValueError("Additive staged map lacks parent topic metadata")
            if old_metadata[field] != new_metadata[field]:
                raise ValueError("Additive staged map changes parent topic metadata")
    for work_id, point in old.items():
        staged_point = new[work_id]
        if _coordinates(point, "Parent") != _coordinates(staged_point, "Staged"):
            raise ValueError("Additive staged map moves a retained point")
        if "keyword_ids" not in point or "keyword_ids" not in staged_point:
            raise ValueError("Additive staged map lacks retained topic IDs")
        if point["keyword_ids"] != staged_point["keyword_ids"]:
            raise ValueError("Additive staged map changes retained topic IDs")
        for field in RETAINED_POINT_PRESENTATION_FIELDS:
            label = field.replace("_", " ").replace("source url", "source URL")
            if field not in point or field not in staged_point:
                raise ValueError(f"Additive staged map lacks retained {label}")
            if point[field] != staged_point[field]:
                raise ValueError(f"Additive staged map changes retained {label}")
        for field in RETAINED_POINT_GROWTH_FIELDS:
            if field not in point or field not in staged_point:
                raise ValueError(f"Additive staged map lacks retained {field}")
            _require_retained_list_growth(
                point[field], staged_point[field], work_id=work_id, field=field
            )
        if "observation_count" not in point or "observation_count" not in staged_point:
            raise ValueError("Additive staged map lacks retained observation count")
        _require_retained_observation_count(
            point["observation_count"],
            staged_point["observation_count"],
            work_id=work_id,
        )
        old_report = point.get("reported_faculty_coauthors", [])
        staged_report = staged_point.get("reported_faculty_coauthors", [])
        if report_digests:
            if {
                k: v for k, v in point.items() if k != "reported_faculty_coauthors"
            } != {
                k: v
                for k, v in staged_point.items()
                if k != "reported_faculty_coauthors"
            }:
                raise ValueError("Reported-only staged map changed other point fields")
            if work_id in report_digests:
                if _digest(staged_report) != report_digests[
                    work_id
                ] or not _report_addition_count(point, staged_point, work_id):
                    raise ValueError("Reported-only staged evidence changed")
                continue
        if old_report != staged_report:
            raise ValueError("Additive staged map changes retained reported coauthors")
    for work_id in placed:
        point = new[work_id]
        if point["keyword_ids"] != [
            UNCLASSIFIED_TOPICS["keyword_id"],
            UNCLASSIFIED_TOPICS["detail_keyword_id"],
        ]:
            raise ValueError("Additive staged map labels new work as reviewed")
        coordinates = _coordinates(point, "Staged")
        if any(not -1.0 <= value <= 1.0 for value in coordinates):
            raise ValueError("Additive staged map has unnormalized placement")
    staged_placements = [
        (work_id, list(_coordinates(new[work_id], "Staged")))
        for work_id in sorted(placed)
    ]
    if _digest(staged_placements) != receipt.get("placed_new_coordinates_sha256"):
        raise ValueError("Additive staged map differs from reviewed work coordinates")


def require_presentation_review(
    report: Mapping[str, Any], approval_path: Path | None = None
) -> dict[str, Any]:
    """Fail before a Hub write if material drift lacks an exact reviewed approval."""

    receipt = dict(report)
    reasons = report.get("material_reasons")
    if not isinstance(reasons, list):
        raise ValueError("Presentation drift report lacks material reasons")
    if not reasons:
        if approval_path is not None:
            raise PresentationDriftError(
                receipt, "unused approval on an unchanged presentation"
            )
        receipt["status"] = "pass_no_material_drift"
        return receipt
    if approval_path is None:
        receipt["status"] = "review_required"
        raise PresentationDriftError(
            receipt, "material drift lacks a reviewed approval"
        )
    try:
        approval = load_json(approval_path)
    except (OSError, ValueError) as error:
        receipt["status"] = "invalid_approval"
        raise PresentationDriftError(receipt, "approval cannot be read") from error
    if not isinstance(approval, Mapping) or set(approval) != {
        "schema_version",
        "decision",
        "prior_revision",
        "source_snapshot_sha256",
        "parent_map_sha256",
        "candidate_map_sha256",
        "report_sha256",
        "reviewed_at",
        "rationale",
    }:
        receipt["status"] = "invalid_approval"
        raise PresentationDriftError(receipt, "approval schema is invalid")
    expected = {
        "schema_version": SCHEMA_VERSION,
        "decision": "accept_refit",
        "prior_revision": report["prior_revision"],
        "source_snapshot_sha256": report["source_snapshot_sha256"],
        "parent_map_sha256": report["parent_map_sha256"],
        "candidate_map_sha256": report["candidate_map_sha256"],
        "report_sha256": report["report_sha256"],
    }
    if any(approval.get(key) != value for key, value in expected.items()):
        receipt["status"] = "stale_approval"
        raise PresentationDriftError(
            receipt, "approval differs from exact parent, source, or candidate"
        )
    reviewed_at = str(approval.get("reviewed_at") or "")
    rationale = str(approval.get("rationale") or "").strip()
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as error:
        receipt["status"] = "invalid_approval"
        raise PresentationDriftError(receipt, "approval date is invalid") from error
    if len(rationale) < 20:
        receipt["status"] = "invalid_approval"
        raise PresentationDriftError(receipt, "approval lacks review date or rationale")
    receipt["status"] = "pass_reviewed_refit"
    receipt["reviewed_approval_sha256"] = hashlib.sha256(
        approval_path.read_bytes()
    ).hexdigest()
    return receipt
