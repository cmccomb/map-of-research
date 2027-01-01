from copy import deepcopy

import pytest

from map_of_research.composite_region import BLANK_TOPICS, UNCLASSIFIED_TOPICS
from scripts.publish_pending_placements import _placement_map, _promoted_row


def test_placement_changes_only_presentation_of_an_exclusive_hold():
    coordinates = {"x": 0.2, "y": -0.1, "tsne_x": 0.3, "tsne_y": 0.2}
    held = {
        "work_id": "held",
        "publication_type": "conference_paper",
        "collaboration_eligible": False,
        "map_eligible": False,
        "map_exclusion_reasons": ["pending_placement_review"],
        "map_region_outlier": False,
        "map_region_documented_override": False,
        **{key: None for key in coordinates},
        **BLANK_TOPICS,
    }
    assert _promoted_row(held, coordinates) == {
        **held,
        **coordinates,
        **UNCLASSIFIED_TOPICS,
        "map_eligible": True,
        "map_exclusion_reasons": [],
    }
    with pytest.raises(ValueError, match="exclusive pending placement hold"):
        _promoted_row(
            {**held, "map_exclusion_reasons": ["low_information_region"]}, coordinates
        )


def test_placement_map_removes_only_the_exact_approved_pending_record():
    pending = {
        "work_id": "held",
        "title": "Placed work",
        "year": 2025,
        "source_url": "https://example.org/work",
        "faculty_ids": ["faculty"],
        "collaboration_eligible": True,
        "release_decision": "selected",
    }
    retained_hold = {**pending, "work_id": "still-held"}
    coordinates = {"x": 0.2, "y": -0.1, "tsne_x": 0.3, "tsne_y": 0.2}
    new_point = {
        **pending,
        **coordinates,
        "department_ids": ["department"],
        "school_ids": ["school"],
    }
    old_point = {**new_point, "work_id": "mapped", "x": 0.7}
    parent = {
        "schema_version": 8,
        "points": [old_point],
        "point_count": 1,
        "pending_publications": [pending, retained_hold],
        "pending_publication_count": 2,
        "excluded_work_count": 7,
        "catalogs": {
            "external_coauthors": [],
            "departments": [{"department_id": "department", "publication_count": 1}],
            "schools": [{"school_id": "school", "publication_count": 1}],
            "faculty": [{"person_id": "faculty", "publication_count": 1}],
        },
        "keywords": [],
        "keyword_levels": [],
    }
    original = deepcopy(parent)
    built = {
        "points": [new_point],
        "catalogs": {"external_coauthors": []},
        "keywords": [],
    }
    review = {
        "placements": {"held": coordinates},
        "generated_at_utc": "2027-01-01T19:00:00+00:00",
    }
    result = _placement_map(parent, built, review)
    assert parent == original
    assert result["points"] == [new_point, old_point]
    assert result["pending_publications"] == [retained_hold]
    assert result["point_count"] == 2
    assert result["excluded_work_count"] == 6
    assert result["catalogs"]["faculty"][0]["publication_count"] == 2
    with pytest.raises(ValueError, match="exact parent pending works"):
        _placement_map(parent, {**built, "points": [new_point, old_point]}, review)
    with pytest.raises(ValueError, match="identity or reviewed coordinates"):
        _placement_map(parent, {**built, "points": [{**new_point, "x": 0.5}]}, review)
