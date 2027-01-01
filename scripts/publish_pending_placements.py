"""Publish an exact, reviewed map-only promotion from an immutable parent."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from map_of_research.atomic_release import (
    CONFIG_NAMES,
    RELEASE_PATHS,
    commit_atomic_release,
)
from map_of_research.composite_region import (
    BLANK_TOPICS,
    COORDINATE_FIELDS,
    UNCLASSIFIED_TOPICS,
)
from map_of_research.hub_card import build_updated_dataset_card
from map_of_research.io import atomic_write_json, load_json, sha256_file
from map_of_research.pending_publications import (
    PENDING_REASON,
    build_pending_publications,
)
from map_of_research.presentation_drift import (
    compare_presentation,
    require_presentation_review,
)
from map_of_research.public_subsets import ids_sha256, require_public_subset_boundary
from map_of_research.publisher import (
    REPO_ID,
    _persist_atomic_intent,
    _workflow_url,
    build_map_artifact,
)
from map_of_research.region_continuity import require_revision
from map_of_research.registry import Registry, load_registry
from map_of_research.release_baseline import pin_prior_release

SHARD = "train-00000-of-00001.parquet"
MAP = "maps/publications.json"
MANIFEST = "maps/manifest.json"
RAW = "snapshots/cmu-engineering-publications.parquet"
SELECTION = "status/browser-public-subset-current.json"
REVIEW_FIELDS = {
    "schema_version",
    "decision",
    "prior_revision",
    "parent_map_sha256",
    "source_snapshot_sha256",
    "source_checkout_commit",
    "generated_at_utc",
    "candidate_map_sha256",
    "placements",
}


def _load_review(path: Path) -> dict:
    review = load_json(path)
    if (
        not isinstance(review, dict)
        or review.keys() != REVIEW_FIELDS
        or type(review["schema_version"]) is not int
        or review["schema_version"] != 1
        or review["decision"] != "promote_pending_as_unclassified"
    ):
        raise ValueError("Pending placement review has invalid scope or schema")
    for field in ("prior_revision", "source_checkout_commit"):
        require_revision(review[field])
    for field in (
        "parent_map_sha256",
        "source_snapshot_sha256",
        "candidate_map_sha256",
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", str(review[field])):
            raise ValueError(f"Pending placement review lacks {field}")
    if (
        dt.datetime.fromisoformat(review["generated_at_utc"]).utcoffset()
        != dt.timedelta()
    ):
        raise ValueError("Pending placement review timestamp must use UTC")
    placements = review["placements"]
    if not isinstance(placements, dict) or not placements:
        raise ValueError("Pending placement review lacks approved coordinates")
    for work_id, coords in placements.items():
        if (
            not re.fullmatch(r"work-[0-9a-f]{64}", work_id)
            or not isinstance(coords, dict)
            or coords.keys() != set(COORDINATE_FIELDS)
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1
                for v in coords.values()
            )
        ):
            raise ValueError(f"Invalid approved pending placement for {work_id}")
    return review


def _public_subsets(source: Path) -> list[dict]:
    selection = load_json(source / SELECTION)
    subsets = [
        {
            "cache_scope": "reviewed_public_subset",
            "person_id": profile["person_id"],
            "scholar_id": profile["scholar_id"],
            "selected_author_pub_ids": profile["selected_author_pub_ids"],
            "selected_ids_sha256": profile["public_subset"]["selected_ids_sha256"],
        }
        for profile in selection["profiles"]
    ]
    ids = [item for subset in subsets for item in subset["selected_author_pub_ids"]]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or ids_sha256(set(ids)) != selection["selected_ids_sha256"]
    ):
        raise ValueError("Pending placement source selection identities differ")
    return subsets


def _validated_parent(parent_path: Path, status: dict) -> None:
    hashes = status["atomic_release"]["sha256_by_path"]
    if hashes.keys() != RELEASE_PATHS or any(
        sha256_file(parent_path / name) != digest for name, digest in hashes.items()
    ):
        raise ValueError(
            "Pending placement parent files differ from the successful release"
        )


def _promoted_row(row: dict, coords: dict) -> dict:
    if (
        row["map_eligible"] is not False
        or row["map_exclusion_reasons"] != [PENDING_REASON]
        or row["map_region_outlier"] is not False
        or type(row["map_region_documented_override"]) is not bool
        or any(row[field] is not None for field in COORDINATE_FIELDS)
        or any(row[field] != expected for field, expected in BLANK_TOPICS.items())
    ):
        raise ValueError(
            f"Work {row['work_id']} lacks an exclusive pending placement hold"
        )
    return {
        **row,
        "map_eligible": True,
        "map_exclusion_reasons": [],
        **coords,
        **UNCLASSIFIED_TOPICS,
    }


def _stage_works(table, placements: dict):
    import pyarrow as pa

    parts = []
    updates = []
    start = 0
    work_ids = table["work_id"].to_pylist()
    if len(set(work_ids)) != len(work_ids) or not placements.keys() <= set(work_ids):
        raise ValueError("Pending placement works lack unique approved identities")
    for index, work_id in enumerate(work_ids):
        if work_id not in placements:
            continue
        row = _promoted_row(table.slice(index, 1).to_pylist()[0], placements[work_id])
        updates.append(row)
        parts.append(table.slice(start, index - start))
        parts.append(pa.Table.from_pylist([row], schema=table.schema))
        start = index + 1
    parts.append(table.slice(start))
    return pa.concat_tables(parts), updates


def _indexed(items: list[dict], key: str) -> dict[str, dict]:
    result = {item[key]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Pending placement parent repeats {key}")
    return result


def _placement_map(parent: dict, built: dict, review: dict) -> dict:
    pending = _indexed(parent["pending_publications"], "work_id")
    before = _indexed(parent["points"], "work_id")
    added = _indexed(built["points"], "work_id")
    if (
        parent["schema_version"] != 8
        or len(pending) != parent["pending_publication_count"]
        or len(before) != parent["point_count"]
        or not pending.keys().isdisjoint(before)
        or added.keys() != review["placements"].keys()
        or not added.keys() <= pending.keys()
    ):
        raise ValueError("Approved placements must promote exact parent pending works")
    known_external = _indexed(parent["catalogs"]["external_coauthors"], "person_id")
    if any(
        known_external.get(row["person_id"]) != row
        for row in built["catalogs"]["external_coauthors"]
    ):
        raise ValueError("Pending placement introduces external coauthor metadata")
    for work_id, row in added.items():
        prior = pending[work_id]
        if (
            prior["release_decision"] != "selected"
            or any(
                prior[field] != row[field]
                for field in (
                    "title",
                    "year",
                    "source_url",
                    "faculty_ids",
                    "collaboration_eligible",
                )
            )
            or any(
                row[field] != value
                for field, value in review["placements"][work_id].items()
            )
        ):
            raise ValueError(
                f"Pending placement changes identity or reviewed coordinates: {work_id}"
            )
    points = sorted((*before.values(), *added.values()), key=lambda row: row["work_id"])
    remaining = [row for work_id, row in pending.items() if work_id not in added]
    catalogs = dict(parent["catalogs"])
    for name, id_field, point_field in (
        ("faculty", "person_id", "faculty_ids"),
        ("departments", "department_id", "department_ids"),
        ("schools", "school_id", "school_ids"),
    ):
        counts = Counter(item for point in points for item in point[point_field])
        if not counts.keys() <= _indexed(catalogs[name], id_field).keys():
            raise ValueError(f"Pending placement refers to an unknown {name} identity")
        catalogs[name] = [
            {**row, "publication_count": counts[row[id_field]]}
            for row in catalogs[name]
        ]
    keywords = _indexed(parent["keywords"], "keyword_id")
    for row in built["keywords"]:
        key = row["keyword_id"]
        existing = keywords.get(key)
        if existing is None:
            keywords[key] = row
            continue
        if any(
            existing[field] != row[field]
            for field in (
                "label",
                "extracted_label",
                "label_reviewed",
                "level",
                "parent_keyword_id",
            )
        ):
            raise ValueError("Pending placement changes retained topic metadata")
        keywords[key] = {
            **existing,
            "publication_count": existing["publication_count"]
            + row["publication_count"],
        }
    ordered_keywords = sorted(
        keywords.values(), key=lambda row: (row["level"], row["label"].casefold())
    )
    levels = Counter(row["level"] for row in ordered_keywords)
    return {
        **parent,
        "generated_at_utc": review["generated_at_utc"],
        "points": points,
        "point_count": len(points),
        "pending_publications": remaining,
        "pending_publication_count": len(remaining),
        "excluded_work_count": parent["excluded_work_count"] - len(added),
        "catalogs": catalogs,
        "keywords": ordered_keywords,
        "keyword_count": len(keywords),
        "keyword_levels": [
            {**row, "keyword_count": levels[row["level"]]}
            for row in parent["keyword_levels"]
        ],
    }


def stage_pending_placement(
    parent_path: Path,
    stage: Path,
    review: dict,
    subsets: list[dict],
    registry: Registry,
) -> tuple[dict[str, Path], dict]:
    """Validate the preserved release boundaries before returning the seven files."""
    import json

    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from datasets import Dataset

    parent_map_sha = sha256_file(parent_path / MAP)
    if parent_map_sha != review["parent_map_sha256"]:
        raise ValueError("Approved pending placement parent map changed")
    parent = load_json(parent_path / MAP)
    parent_manifest = load_json(parent_path / MANIFEST)
    if (
        parent_manifest["presentation_drift"]["source_snapshot_sha256"]
        != review["source_snapshot_sha256"]
    ):
        raise ValueError("Approved pending placement source snapshot changed")
    datasets = {}
    tables = {}
    for name in CONFIG_NAMES:
        relative = f"{name}/{SHARD}"
        path = stage / relative
        path.parent.mkdir(parents=True)
        table = pq.read_table(parent_path / relative)
        if name == "works":
            table, updates = _stage_works(table, review["placements"])
            Dataset(table).to_parquet(str(path))
            if not pq.read_table(path).equals(table):
                raise ValueError("Staged pending works fail exact Parquet readback")
        else:
            shutil.copyfile(parent_path / relative, path)
        datasets[name] = Dataset(table), path
        tables[name] = table

    built = build_map_artifact(
        pd.DataFrame(updates), registry, generated_at_utc=review["generated_at_utc"]
    )
    artifact = _placement_map(parent, built, review)
    pending_ids = [row["work_id"] for row in parent["pending_publications"]]
    ids = pa.array(pending_ids)
    profiles = tables["profile_publications"]
    held_profiles = pd.DataFrame(
        profiles.filter(pc.is_in(profiles["work_id"], value_set=ids)).to_pylist()
    )
    held_works = pq.read_table(parent_path / f"works/{SHARD}").drop(["embedding"])
    held_works = pd.DataFrame(
        held_works.filter(pc.is_in(held_works["work_id"], value_set=ids)).to_pylist()
    )
    if (
        build_pending_publications(
            held_works, held_profiles, subsets, registry, pending_ids
        )
        != parent["pending_publications"]
    ):
        raise ValueError("Pending placement parent fails exact public source binding")
    frames = {
        name: table.drop(["embedding"]).to_pandas()
        if name == "works"
        else table.to_pandas()
        for name, table in tables.items()
    }
    require_public_subset_boundary(frames, subsets, artifact=artifact)

    artifact_path = stage / MAP
    artifact_path.parent.mkdir()
    artifact_path.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    candidate_map_sha = sha256_file(artifact_path)
    if candidate_map_sha != review["candidate_map_sha256"]:
        raise ValueError(
            "Staged pending placement map differs from the reviewed preview"
        )
    presentation = require_presentation_review(
        compare_presentation(
            parent,
            artifact,
            prior_revision=review["prior_revision"],
            source_snapshot_sha256=review["source_snapshot_sha256"],
            parent_map_sha256=parent_map_sha,
            candidate_map_sha256=candidate_map_sha,
        )
    )
    promotion = {
        "work_ids_sha256": ids_sha256(set(review["placements"])),
        "promoted_count": len(review["placements"]),
        "pending_publication_count": artifact["pending_publication_count"],
        "public_subset_count": len(subsets),
    }
    manifest = {
        field: parent_manifest[field]
        for field in (
            "schema_version",
            "quality_assessment_version",
            "keyword_model_version",
            "topic_label_review_version",
            "region_audit_version",
            "layout_version",
            "default_layout_id",
            "layouts",
            "dataset_commits",
            "dataset_revision_policy",
        )
    }
    manifest.update(
        {
            "generated_at_utc": review["generated_at_utc"],
            "artifact": {
                key: artifact[key] if key != "file" else artifact_path.name
                for key in parent_manifest["artifact"]
            },
            "presentation_drift": presentation,
            "pending_placement_review": promotion,
        }
    )
    atomic_write_json(stage / MANIFEST, manifest)
    (stage / "README.md").write_text(
        build_updated_dataset_card(
            (parent_path / "README.md").read_text(encoding="utf-8"),
            datasets,
        ),
        encoding="utf-8",
    )
    files = {name: stage / name for name in sorted(RELEASE_PATHS)}
    return files, {
        "status": "pass",
        "gate": "exact-reviewed-pending-placement-v1",
        "prior_revision": review["prior_revision"],
        "source_snapshot_sha256": review["source_snapshot_sha256"],
        "stage_sha256_by_path": {
            name: sha256_file(path) for name, path in files.items()
        },
        "map_points": artifact["point_count"],
        "presentation_drift": presentation,
        "promotion": promotion,
    }


def _git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--status-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--parent-dir", type=Path, help="Local, receipt-verified parent for dry runs"
    )
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    review = _load_review(args.review)
    revision = review["prior_revision"]
    producer_commit = require_revision(_git_head(args.producer))
    source_commit = require_revision(_git_head(args.source))
    if (
        source_commit != review["source_checkout_commit"]
        or sha256_file(args.source / RAW) != review["source_snapshot_sha256"]
    ):
        raise ValueError("Pending placement release source differs from its approval")
    if pin_prior_release(args.status_dir) != revision:
        raise ValueError("Approved pending placement release parent is stale")
    old_status = load_json(args.status_dir / "last-successful-upload.json")
    if old_status["raw_snapshot_sha256"] != review["source_snapshot_sha256"]:
        raise ValueError("Successful release refers to a different raw snapshot")
    hf_token = os.environ.get("HF_TOKEN")
    if args.publish and (
        args.parent_dir or not hf_token or not os.environ.get("MAP_DURABLE_INTENT_REPO")
    ):
        raise ValueError(
            "Pending placement publication requires a hosted parent and remote intent"
        )
    registry_dir = args.producer / "registry"
    registry = load_registry(
        *(
            registry_dir / f"{name}.csv"
            for name in ("people", "memberships", "departments", "schools")
        )
    )
    with tempfile.TemporaryDirectory(
        prefix="pending-placement-parent-"
    ) as download_dir:
        parent = args.parent_dir or Path(download_dir)
        if args.parent_dir is None:
            if (
                HfApi(token=hf_token).repo_info(REPO_ID, repo_type="dataset").sha
                != revision
            ):
                raise ValueError(
                    "Hosted dataset has moved since pending placement review"
                )
            for name in sorted(RELEASE_PATHS):
                hf_hub_download(
                    REPO_ID,
                    name,
                    repo_type="dataset",
                    revision=revision,
                    token=hf_token,
                    local_dir=parent,
                )
        _validated_parent(parent, old_status)
        files, gate = stage_pending_placement(
            parent,
            args.output_dir / "stage",
            review,
            _public_subsets(args.source),
            registry,
        )
    gate["approval_sha256"] = sha256_file(args.review)
    atomic_write_json(args.output_dir / "verified-stage.json", gate)
    if not args.publish:
        return 0

    status_path = args.status_dir / "last-upload.json"
    status = {
        **old_status,
        "prior_revision": revision,
        "producer_commit": producer_commit,
        "snapshot_commit": source_commit,
        "workflow_url": _workflow_url(),
        "started_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "finished_at_utc": None,
    }
    status.pop("artifact_commit", None)
    status.pop("atomic_release", None)

    def checkpoint(intent):
        _persist_atomic_intent(intent, status=status, status_path=status_path)

    new_revision, receipt = commit_atomic_release(
        files,
        prewrite_gate=gate,
        repo_id=REPO_ID,
        hf_token=hf_token,
        prior_revision=revision,
        commit_message="Publish reviewed pending publication placements",
        intent_sink=checkpoint,
        intent_metadata={
            "producer_commit": producer_commit,
            "snapshot_commit": source_commit,
            "workflow_url": _workflow_url(),
        },
    )
    published_map = load_json(files[MAP])
    status.update(
        {
            "status": "success",
            "artifact_commit": new_revision,
            "atomic_release": receipt,
            "finished_at_utc": dt.datetime.now(dt.UTC).isoformat(),
            "error_type": None,
            "error_message": None,
            "mapped_works": gate["map_points"],
            "excluded_works": old_status["excluded_works"]
            - gate["promotion"]["promoted_count"],
            "keywords": published_map["keyword_count"],
            "detail_keywords": next(
                row["keyword_count"]
                for row in published_map["keyword_levels"]
                if row["level"] == 1
            ),
            "pending_placement_review": gate["promotion"],
        }
    )
    atomic_write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
