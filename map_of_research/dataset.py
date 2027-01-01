"""Loss-aware dataset normalization for people, works, and relationships."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .attribution import AttributionReviews
from .contexts import AUTHORED_PUBLICATION_TYPES, ReviewedContext
from .doi import DOI_PATTERN, decode_acs_plus
from .doi_aliases import ReviewedDoiAlias
from .exclusions import ReviewedExclusion
from .provisional_holds import ProvisionalHold
from .quality import QUALITY_ASSESSMENT_VERSION, assess_publication
from .registry import Registry

NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
CURATED_PUBLICATION_TYPES = frozenset({"publication", "doctoral_dissertation"})


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return [value]


def normalize_title(value: str) -> str:
    """Normalize exact title variants conservatively for work identity."""

    return NON_ALPHANUMERIC.sub(" ", value.casefold()).strip()


def _clean_text(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    return "" if text.casefold() in {"nan", "<na>"} else text


def _curated_publication_type(row: Any) -> str:
    if row.source_type != "curated_verified":
        return "publication"
    try:
        source = json.loads(str(row.source_record_json))
    except (TypeError, ValueError) as error:
        raise ValueError("Curated observation lacks its source record") from error
    if not isinstance(source, Mapping):
        raise ValueError("Curated source record must be an object")
    publication_type = str(source.get("publication_type") or "publication").strip()
    if publication_type not in CURATED_PUBLICATION_TYPES:
        raise ValueError("Curated source has an unknown publication type")
    return publication_type


def _year(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _doi(*values: Any) -> str:
    for value in values:
        match = DOI_PATTERN.search(decode_acs_plus(_clean_text(value)))
        if match:
            return match.group(0).rstrip(".,;)").casefold()
    return ""


def _decoded_doi_text(value: Any) -> str:
    """Expose encoded DOI mentions for review without rewriting the source field."""

    text = _clean_text(value)
    for _ in range(8):
        decoded = html.unescape(unquote(text))
        if decoded == text:
            return text
        text = decoded
    raise ValueError("Authored Scholar context DOI encoding exceeds review limit")


def _hash_id(prefix: str, value: str) -> str:
    return f"{prefix}-{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _observation_identity(row: Any) -> str:
    return _hash_id("observation", f"{row.scholar_id}\0{row.author_pub_id}")


def _work_identity(
    row: Any,
    *,
    curated_title_year_dois: Mapping[tuple[str, int], set[str]] | None = None,
    curated_title_year_native_ids: Mapping[tuple[str, int], set[str]] | None = None,
    context: ReviewedContext | None = None,
) -> tuple[str, str, str]:
    if context is not None and context.canonical_work_id:
        return (
            context.canonical_work_id,
            "reviewed_canonical_binding",
            context.verified_doi,
        )
    if context is not None and context.publication_type == "patent":
        return (
            _hash_id("work", f"patent-document:{context.document_id}"),
            "patent_document",
            "",
        )
    if context is not None and context.verified_doi:
        doi = context.verified_doi
        return _hash_id("work", f"doi:{doi}"), "reviewed_context_doi", doi
    if context is not None and context.publication_type == "publication":
        value = f"profile-publication:{row.scholar_id}\0{row.author_pub_id}"
        return _hash_id("work", value), "profile_publication", ""
    native_id = _clean_text(getattr(row, "source_native_id", ""))
    if (
        getattr(row, "source_type", "scholar") == "author_site"
        and not native_id
        and not _doi(getattr(row, "source_doi", ""))
    ):
        raise ValueError("Author-site observation lacks its source-native ID")
    if native_id and not _doi(getattr(row, "source_doi", "")):
        return _hash_id("work", f"native:{native_id}"), "source_native_id", ""
    doi = _doi(
        getattr(row, "source_doi", ""),
        row.source_url,
        row.citation,
        row.source_record_json,
    )
    if doi:
        return _hash_id("work", f"doi:{doi}"), "doi", doi
    normalized_title = normalize_title(str(row.title))
    year = _year(row.year)
    if normalized_title and year is not None:
        candidate_dois = (curated_title_year_dois or {}).get(
            (normalized_title, year), set()
        )
        candidate_native_ids = (curated_title_year_native_ids or {}).get(
            (normalized_title, year), set()
        )
        if len(candidate_dois) == 1 and not candidate_native_ids:
            curated_doi = next(iter(candidate_dois))
            return (
                _hash_id("work", f"doi:{curated_doi}"),
                "curated_title_year",
                curated_doi,
            )
        if not candidate_dois and len(candidate_native_ids) == 1:
            curated_native_id = next(iter(candidate_native_ids))
            return (
                _hash_id("work", f"native:{curated_native_id}"),
                "curated_native_title_year",
                "",
            )
        value = f"title-year:{normalized_title}\0{year}"
        return _hash_id("work", value), "normalized_title_year", ""
    value = f"profile-publication:{row.scholar_id}\0{row.author_pub_id}"
    return _hash_id("work", value), "profile_publication", ""


def _validate_authored_context(row: Any, context: ReviewedContext) -> None:
    """Bind a reviewed type and DOI to the exact effective Scholar citation."""

    if context.publication_type == "publication":
        source = str(row.source_url)
        parsed = urlparse(source)
        query = parse_qs(parsed.query, keep_blank_values=True)
        if (
            row.source_type != "scholar"
            or not context.expected_title
            or context.expected_title != str(row.title)
            or type(context.expected_year) is not int
            or context.expected_year != _year(row.year)
            or row.year != context.expected_year
            or context.evidence_url != source
            or parsed.scheme != "https"
            or parsed.hostname
            not in {
                "scholar.google.com",
                "scholar.google.ca",
                "scholar.google.co.jp",
                "scholar.google.co.in",
                "scholar.google.de",
            }
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port is not None
            or parsed.path != "/citations"
            or query.get("user") != [str(row.scholar_id)]
            or query.get("citation_for_view") != [str(row.author_pub_id)]
            or context.collaboration_eligible is not False
            or not context.map_eligible
            or context.verified_doi
        ):
            raise ValueError(
                "Scholar-profile publication context differs from exact source citation"
            )
        try:
            captured = json.loads(str(row.source_record_json))
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Scholar-profile publication context needs exact captured fields"
            ) from error
        if (
            not isinstance(captured, dict)
            or captured.get("author_pub_id") != str(row.author_pub_id)
            or captured.get("title") != context.expected_title
            or captured.get("pub_year") != str(context.expected_year)
            or captured.get("pub_url") != source
            or captured.get("venue") != str(row.venue)
        ):
            raise ValueError(
                "Scholar-profile publication context differs from exact captured fields"
            )
        decoded_dois: set[str] = set()
        for value in (
            row.source_doi,
            row.source_url,
            row.citation,
            row.source_record_json,
        ):
            for match in DOI_PATTERN.finditer(_decoded_doi_text(value)):
                token = match.group(0)
                if DOI_PATTERN.search(token, 1):
                    raise ValueError(
                        "Scholar-profile publication context has ambiguous source DOI"
                    )
                decoded_dois.add(token.rstrip(".,;)").casefold())
        parsed_doi = _doi(
            row.source_doi, row.source_url, row.citation, row.source_record_json
        )
        if len(decoded_dois) > 1 or decoded_dois not in (set(), {parsed_doi}):
            raise ValueError(
                "Scholar-profile publication context has ambiguous source DOI"
            )
        return
    if context.publication_type not in AUTHORED_PUBLICATION_TYPES:
        return
    if (
        row.source_type != "scholar"
        or not context.expected_title
        or context.expected_title != str(row.title)
        or type(context.expected_year) is not int
        or context.expected_year != _year(row.year)
    ):
        raise ValueError("Authored Scholar context citation title or year changed")
    if type(context.collaboration_eligible) is not bool or (
        context.collaboration_eligible and not context.map_eligible
    ):
        raise ValueError("Authored Scholar context needs reviewed collaboration status")
    if type(context.verified_doi) is not str or (
        context.verified_doi
        and (
            not DOI_PATTERN.fullmatch(context.verified_doi)
            or context.verified_doi != context.verified_doi.casefold()
        )
    ):
        raise ValueError("Authored Scholar context has an invalid verified DOI")
    if not context.reason or not context.evidence_url.startswith("https://"):
        raise ValueError("Authored Scholar context needs primary-source evidence")
    observed_dois = {
        match.group(0).rstrip(".,;)").casefold()
        for value in (
            row.source_doi,
            row.source_url,
            row.citation,
            row.source_record_json,
        )
        for match in DOI_PATTERN.finditer(_decoded_doi_text(value))
    }
    if len(observed_dois) > 1 or observed_dois - {context.verified_doi}:
        raise ValueError("Authored Scholar context DOI conflicts with source")


def _best_text(values: list[Any]) -> str:
    cleaned = [_clean_text(value) for value in values]
    nonempty = [value for value in cleaned if value]
    if not nonempty:
        return ""
    counts = Counter(nonempty)
    return min(
        counts,
        key=lambda value: (-counts[value], -len(value), value.casefold()),
    )


def _source_values(records: list[Any], field: str) -> list[Any]:
    """Use Scholar for a populated field, then verified records for gaps."""

    scholar_values = [
        getattr(record, field)
        for record in records
        if record.source_type == "scholar" and _clean_text(getattr(record, field))
    ]
    return scholar_values or [getattr(record, field) for record in records]


def _variants(values: list[Any]) -> list[str]:
    return sorted(
        {_clean_text(value) for value in values if _clean_text(value)},
        key=lambda value: (value.casefold(), value),
    )


def _mode_year(values: list[Any]) -> int | None:
    years = [_year(value) for value in values]
    present = [value for value in years if value is not None]
    if not present:
        return None
    counts = Counter(present)
    return min(counts, key=lambda value: (-counts[value], value))


def _normalize_memberships(value: Any) -> list[dict[str, Any]]:
    memberships = []
    for item in _as_list(value):
        if not isinstance(item, Mapping):
            raise ValueError("Observation membership must be an object")
        included = item.get("included", False)
        if isinstance(included, str):
            included = included.casefold() == "true"
        memberships.append(
            {
                "department_id": _clean_text(item.get("department_id")),
                "role": _clean_text(item.get("role")),
                "included": bool(included),
                "legacy_label": _clean_text(item.get("legacy_label")),
                "source_url": _clean_text(item.get("source_url")),
                "verified_at": _clean_text(item.get("verified_at")),
            }
        )
    return memberships


def build_dataset_tables(
    observations: Any,
    registry: Registry,
    exclusions: Mapping[tuple[str, str], ReviewedExclusion] | None = None,
    doi_aliases: Mapping[tuple[str, str], ReviewedDoiAlias] | None = None,
    attribution_reviews: AttributionReviews | None = None,
    contexts: Mapping[tuple[str, str], ReviewedContext] | None = None,
    provisional_holds: Mapping[tuple[str, str], ProvisionalHold] | None = None,
) -> dict[str, Any]:
    """Build retained observations plus canonical people/work relationship tables."""

    import pandas

    reviewed_aliases = doi_aliases or {}
    profile_publications = observations.copy()
    if "source_type" not in profile_publications:
        profile_publications["source_type"] = "scholar"
    for column, default in (
        ("source_doi", ""),
        ("source_native_id", ""),
        ("source_verified_at", ""),
        ("source_verification_urls", []),
        ("external_coauthors", []),
    ):
        if column not in profile_publications:
            profile_publications[column] = [
                default for _ in range(len(profile_publications))
            ]
    if contexts:
        observed_context_ids = Counter(
            (str(row.scholar_id), str(row.author_pub_id))
            for row in profile_publications.itertuples(index=False)
        )
        present_scholar_ids = {
            str(value) for value in profile_publications["scholar_id"]
        }
        for key, context in contexts.items():
            if (
                context.publication_type == "publication"
                or (
                    context.publication_type in AUTHORED_PUBLICATION_TYPES
                    and key[0] in present_scholar_ids
                )
            ) and observed_context_ids[key] != 1:
                raise ValueError(
                    "Reviewed Scholar context ID must occur exactly once "
                    f"in the selected source: {key}"
                )
    curated_title_year_dois: dict[tuple[str, int], set[str]] = {}
    curated_title_year_native_ids: dict[tuple[str, int], set[str]] = {}
    for row in profile_publications.itertuples(index=False):
        if row.source_type != "curated_verified":
            continue
        doi = _doi(row.source_doi)
        title = normalize_title(str(row.title))
        year = _year(row.year)
        if doi and title and year is not None:
            curated_title_year_dois.setdefault((title, year), set()).add(doi)
        native_id = _clean_text(row.source_native_id)
        if native_id and title and year is not None:
            curated_title_year_native_ids.setdefault((title, year), set()).add(
                native_id
            )
    observation_ids: list[str] = []
    work_ids: list[str] = []
    match_methods: list[str] = []
    dois: list[str] = []
    map_eligibility: list[bool] = []
    exclusion_reasons: list[list[str]] = []
    review_codes: list[str] = []
    review_reasons: list[str] = []
    review_evidence_urls: list[str] = []
    review_dates: list[str] = []
    attribution_statuses: list[str] = []
    attribution_evidence_urls: list[str] = []
    publication_types: list[str] = []
    document_ids: list[str] = []
    context_reasons: list[str] = []
    context_evidence_urls: list[str] = []
    context_dates: list[str] = []
    context_display_contributors: list[str] = []
    collaboration_eligibility: list[bool] = []
    unmapped_work_reasons: dict[str, set[str]] = {}
    known_person_titles = {
        normalize_title(person.display_name) for person in registry.people
    }
    for position, row in enumerate(profile_publications.itertuples(index=False)):
        key = (str(row.scholar_id), str(row.author_pub_id))
        context = (contexts or {}).get(key)
        if context is not None:
            _validate_authored_context(row, context)
        if row.source_type == "author_site":
            source_publication_type = (
                _clean_text(row.source_output_type) or "publication"
            )
        else:
            source_publication_type = _curated_publication_type(row)
        observation_ids.append(_observation_identity(row))
        alias = reviewed_aliases.get(key)
        if (
            alias is not None
            and context is not None
            and context.verified_doi
            and alias.doi != context.verified_doi
        ):
            raise ValueError(
                "Authored Scholar context DOI conflicts with reviewed alias"
            )
        if alias is not None and row.source_type == "scholar":
            source_doi = _doi(row.source_doi)
            if source_doi and source_doi != alias.doi:
                raise ValueError("Reviewed DOI alias conflicts with a source DOI")
            doi = alias.doi
            work_id = _hash_id("work", f"doi:{doi}")
            method = "reviewed_version_alias"
            index = profile_publications.index[position]
            profile_publications.at[index, "source_verified_at"] = max(
                _clean_text(row.source_verified_at), alias.verified_at
            )
            profile_publications.at[index, "source_verification_urls"] = sorted(
                {*_as_list(row.source_verification_urls), *alias.evidence_urls}
            )
        else:
            work_id, method, doi = _work_identity(
                row,
                curated_title_year_dois=curated_title_year_dois,
                curated_title_year_native_ids=curated_title_year_native_ids,
                context=context,
            )
            if context is not None and context.verified_doi:
                index = profile_publications.index[position]
                profile_publications.at[index, "source_verified_at"] = max(
                    _clean_text(row.source_verified_at), context.verified_at
                )
                profile_publications.at[index, "source_verification_urls"] = sorted(
                    {*_as_list(row.source_verification_urls), context.evidence_url}
                )
        work_ids.append(work_id)
        match_methods.append(method)
        dois.append(doi)
        quality = assess_publication(
            title=str(row.title),
            year=_year(row.year),
            doi=doi,
            source_url=_clean_text(row.source_url),
        )
        reasons = list(quality.exclusion_reasons)
        if normalize_title(str(row.title)) in known_person_titles:
            reasons.append("person_or_citation_index")
        review = (exclusions or {}).get(key)
        if review is not None:
            reasons.append(f"reviewed_{review.reason_code}")
        attribution = (
            attribution_reviews.confirmed.get(key) if attribution_reviews else None
        )
        provisional_hold = (provisional_holds or {}).get(key)
        held_profile = (
            attribution_reviews is not None
            and row.source_type == "scholar"
            and str(row.scholar_id) in attribution_reviews.held_profiles
        )
        if held_profile and attribution is None and review is None:
            reasons.append("attribution_unconfirmed")
        if provisional_hold is not None:
            reasons.append("attribution_provisional_hold")
        attribution_statuses.append(
            "confirmed"
            if attribution
            else "held"
            if (held_profile and not review) or provisional_hold is not None
            else ""
        )
        attribution_evidence_urls.append(
            attribution.evidence_url
            if attribution
            else (
                provisional_hold.primary_evidence_url or provisional_hold.evidence_url
            )
            if provisional_hold
            else ""
        )
        if context is not None:
            context_exclusion = ""
            if context.publication_type == "withdrawn_article":
                context_exclusion = "reviewed_withdrawn_article"
            elif not context.map_eligible:
                context_exclusion = "reviewed_context_not_mapped"
            if context_exclusion:
                reasons.append(context_exclusion)
                unmapped_work_reasons.setdefault(work_id, set()).add(context_exclusion)
        review_codes.append(review.reason_code if review else "")
        review_reasons.append(review.reason if review else "")
        review_evidence_urls.append(review.evidence_url if review else "")
        review_dates.append(review.verified_at if review else "")
        publication_types.append(
            context.publication_type if context else source_publication_type
        )
        document_ids.append(context.document_id if context else "")
        context_reasons.append(context.reason if context else "")
        context_evidence_urls.append(context.evidence_url if context else "")
        context_dates.append(context.verified_at if context else "")
        context_display_contributors.append(
            context.display_contributors if context else ""
        )
        stable_reasons = list(dict.fromkeys(reasons))
        map_eligibility.append(not stable_reasons)
        exclusion_reasons.append(stable_reasons)
        collaboration_eligibility.append(
            not stable_reasons
            and row.source_type != "author_site"
            and (
                context is None
                or context.publication_type == "conference_presentation"
                or (
                    context.publication_type in AUTHORED_PUBLICATION_TYPES
                    and context.collaboration_eligible is True
                )
            )
            and source_publication_type == "publication"
        )
    for index, work_id in enumerate(work_ids):
        if work_id in unmapped_work_reasons:
            map_eligibility[index] = False
            collaboration_eligibility[index] = False
            for reason in sorted(unmapped_work_reasons[work_id]):
                if reason not in exclusion_reasons[index]:
                    exclusion_reasons[index].append(reason)
    profile_publications.insert(0, "observation_id", observation_ids)
    profile_publications.insert(1, "work_id", work_ids)
    profile_publications.insert(2, "work_match_method", match_methods)
    profile_publications.insert(3, "doi", dois)
    profile_publications.insert(4, "map_eligible", map_eligibility)
    profile_publications.insert(5, "map_exclusion_reasons", exclusion_reasons)
    profile_publications.insert(6, "review_exclusion_code", review_codes)
    profile_publications.insert(7, "review_exclusion_reason", review_reasons)
    profile_publications.insert(8, "review_evidence_url", review_evidence_urls)
    profile_publications.insert(9, "review_verified_at", review_dates)
    profile_publications.insert(10, "publication_type", publication_types)
    profile_publications.insert(11, "source_document_id", document_ids)
    profile_publications.insert(12, "context_review_reason", context_reasons)
    profile_publications.insert(13, "context_evidence_url", context_evidence_urls)
    profile_publications.insert(14, "context_verified_at", context_dates)
    profile_publications.insert(
        15, "context_display_contributors", context_display_contributors
    )
    profile_publications.insert(16, "collaboration_eligible", collaboration_eligibility)
    profile_publications.insert(
        17, "quality_assessment_version", QUALITY_ASSESSMENT_VERSION
    )
    profile_publications.insert(11, "review_attribution_status", attribution_statuses)
    profile_publications.insert(
        12, "review_attribution_evidence_url", attribution_evidence_urls
    )

    school_titles = registry.school_catalog()
    school_by_department = {
        department.department_id: department.school_id
        for department in registry.departments
    }
    authorship_rows: list[dict[str, Any]] = []
    for row in profile_publications.itertuples(index=False):
        if not row.map_eligible:
            continue
        memberships = _normalize_memberships(row.memberships)
        authorship_rows.append(
            {
                "work_id": row.work_id,
                "person_id": row.person_id,
                "observation_id": row.observation_id,
                "scholar_id": row.scholar_id,
                "author_pub_id": row.author_pub_id,
                "display_name": row.display_name,
                "department_ids": sorted(
                    {
                        membership["department_id"]
                        for membership in memberships
                        if membership["included"]
                    }
                ),
                "school_ids": sorted(
                    {
                        school_by_department[membership["department_id"]]
                        for membership in memberships
                        if membership["included"]
                    }
                ),
                "memberships": memberships,
                "fetched_at_utc": row.fetched_at_utc,
                "source_type": row.source_type,
                "contributor_role": {
                    "patent": "inventor",
                    "edited_book": "editor",
                    "panel_transcript": "participant",
                }.get(row.publication_type, "author"),
            }
        )
    authorships = pandas.DataFrame(
        authorship_rows,
        columns=(
            "work_id",
            "person_id",
            "observation_id",
            "scholar_id",
            "author_pub_id",
            "display_name",
            "department_ids",
            "school_ids",
            "memberships",
            "fetched_at_utc",
            "source_type",
            "contributor_role",
        ),
    )

    department_titles = registry.department_catalog()
    work_rows: list[dict[str, Any]] = []
    reviewed_published_targets = {
        alias.target_observation.author_pub_id
        for alias in reviewed_aliases.values()
        if alias.target_observation is not None
    }
    reviewed_published_displays = {}
    for alias in reviewed_aliases.values():
        target = alias.target_observation
        if target is None or target.published_display is None:
            continue
        identity = _hash_id("work", f"doi:{alias.doi}")
        pinned_display = (target.author_pub_id, target.published_display)
        if (
            identity in reviewed_published_displays
            and reviewed_published_displays[identity] != pinned_display
        ):
            raise ValueError(f"Conflicting reviewed published displays for {identity}")
        reviewed_published_displays[identity] = pinned_display
    for work_id, group in profile_publications.groupby("work_id", sort=True):
        records = list(group.itertuples(index=False))
        eligible_records = [record for record in records if record.map_eligible]
        canonical_records = eligible_records or records
        published_display = None
        if work_id in reviewed_published_displays:
            target_pub_id, published_display = reviewed_published_displays[work_id]
            if not any(
                record.source_type == "author_site"
                and record.author_pub_id == target_pub_id
                for record in canonical_records
            ):
                raise ValueError(
                    f"Reviewed published display target missing from {work_id}"
                )
        contextual_records = (
            [
                record
                for record in records
                if "attribution_provisional_hold" not in record.map_exclusion_reasons
            ]
            if eligible_records
            else records
        )
        map_eligible = bool(eligible_records)
        reviewed_types = {
            record.publication_type
            for record in contextual_records
            if record.publication_type != "publication"
        }
        if len(reviewed_types) > 1:
            raise ValueError(f"Conflicting reviewed publication types for {work_id}")
        publication_type = next(iter(reviewed_types), "publication")
        collaboration_eligible = (
            map_eligible
            and publication_type
            in {"publication", "conference_presentation"} | AUTHORED_PUBLICATION_TYPES
            and all(record.collaboration_eligible for record in eligible_records)
        )
        people: dict[str, str] = {}
        included_memberships: dict[tuple[str, str], dict[str, str]] = {}
        for record in eligible_records:
            people[str(record.person_id)] = str(record.display_name)
            for membership in _normalize_memberships(record.memberships):
                if not membership["included"]:
                    continue
                key = (str(record.person_id), membership["department_id"])
                included_memberships[key] = {
                    "person_id": str(record.person_id),
                    "display_name": str(record.display_name),
                    "department_id": membership["department_id"],
                    "department_title": department_titles[membership["department_id"]],
                    "school_id": school_by_department[membership["department_id"]],
                    "school_title": school_titles[
                        school_by_department[membership["department_id"]]
                    ],
                    "role": membership["role"],
                }
        memberships = sorted(
            included_memberships.values(),
            key=lambda item: (
                item["department_id"],
                item["display_name"].casefold(),
            ),
        )
        department_ids = sorted(
            {membership["department_id"] for membership in memberships}
        )
        school_ids = sorted({membership["school_id"] for membership in memberships})
        years = [record.year for record in canonical_records]
        published_records = []
        for record in canonical_records:
            if (
                record.source_type == "author_site"
                and record.author_pub_id in reviewed_published_targets
            ):
                published_records.append(record)
                continue
            alias = reviewed_aliases.get(
                (str(record.scholar_id), str(record.author_pub_id))
            )
            if alias is not None and alias.relationship == "version_of_record":
                published_records.append(record)
        fetched = sorted(
            str(record.fetched_at_utc)
            for record in canonical_records
            if record.source_type == "scholar" and str(record.fetched_at_utc)
        )
        external_coauthors: dict[str, dict[str, str]] = {}
        for record in eligible_records:
            if not collaboration_eligible or not record.collaboration_eligible:
                continue
            for coauthor in _as_list(record.external_coauthors):
                if not isinstance(coauthor, Mapping):
                    raise ValueError("External coauthor provenance must be an object")
                person_id = _clean_text(coauthor.get("person_id"))
                details = {
                    "person_id": person_id,
                    "display_name": _clean_text(coauthor.get("display_name")),
                    "source_url": _clean_text(coauthor.get("source_url")),
                }
                if (
                    person_id in external_coauthors
                    and external_coauthors[person_id] != details
                ):
                    raise ValueError("Conflicting external coauthor provenance")
                external_coauthors[person_id] = details
        work_rows.append(
            {
                "work_id": work_id,
                "map_eligible": map_eligible,
                "publication_type": publication_type,
                "source_document_id": _best_text(
                    [record.source_document_id for record in contextual_records]
                ),
                "collaboration_eligible": collaboration_eligible,
                "context_evidence_urls": _variants(
                    [record.context_evidence_url for record in contextual_records]
                ),
                "display_contributors": _best_text(
                    [
                        record.context_display_contributors
                        for record in contextual_records
                    ]
                ),
                "has_included_source_profile": any(
                    membership["included"]
                    for record in canonical_records
                    for membership in _normalize_memberships(record.memberships)
                ),
                "map_exclusion_reasons": []
                if map_eligible
                else sorted(
                    {
                        reason
                        for record in records
                        for reason in record.map_exclusion_reasons
                    }
                ),
                "quality_assessment_version": QUALITY_ASSESSMENT_VERSION,
                "work_match_method": _best_text(
                    [record.work_match_method for record in canonical_records]
                ),
                "doi": _best_text([record.doi for record in canonical_records]),
                "title": (
                    published_display.title
                    if published_display is not None
                    else _best_text(
                        _source_values(published_records or canonical_records, "title")
                    )
                ),
                "title_variants": _variants(
                    [record.title for record in canonical_records]
                ),
                "authors": _best_text(_source_values(canonical_records, "authors")),
                "author_variants": _variants(
                    [record.authors for record in canonical_records]
                ),
                "year": (
                    published_display.year
                    if published_display is not None
                    else _mode_year(
                        [record.year for record in published_records]
                        if published_records
                        else _source_values(canonical_records, "year")
                    )
                ),
                "year_variants": sorted(
                    {
                        year
                        for year in (_year(value) for value in years)
                        if year is not None
                    }
                ),
                "venue": (
                    published_display.venue
                    if published_display is not None
                    else _best_text(
                        [record.venue for record in published_records]
                        if published_records
                        else _source_values(canonical_records, "venue")
                    )
                ),
                "venue_variants": _variants(
                    [record.venue for record in canonical_records]
                ),
                "citation": _best_text(_source_values(canonical_records, "citation")),
                "citation_variants": _variants(
                    [record.citation for record in canonical_records]
                ),
                "citation_count": max(
                    (
                        int(value)
                        for value in _source_values(canonical_records, "citation_count")
                    ),
                    default=0,
                ),
                "source_urls": _variants(
                    [record.source_url for record in canonical_records]
                ),
                "source_types": sorted(
                    {str(record.source_type) for record in canonical_records}
                ),
                "source_native_ids": sorted(
                    {
                        str(record.source_native_id)
                        for record in canonical_records
                        if record.source_native_id
                    }
                ),
                "source_verified_at": max(
                    (str(record.source_verified_at) for record in canonical_records),
                    default="",
                ),
                "source_verification_urls": sorted(
                    {
                        str(url)
                        for record in canonical_records
                        for url in _as_list(record.source_verification_urls)
                        if url
                    }
                ),
                "external_coauthors": [
                    external_coauthors[person_id]
                    for person_id in sorted(external_coauthors)
                ],
                "external_coauthor_ids": sorted(external_coauthors),
                "person_ids": sorted(people),
                "faculty": [people[person_id] for person_id in sorted(people)],
                "department_ids": department_ids,
                "department_titles": [
                    department_titles[department_id] for department_id in department_ids
                ],
                "school_ids": school_ids,
                "school_titles": [school_titles[school_id] for school_id in school_ids],
                "memberships": memberships,
                "scholar_ids": sorted(
                    {
                        str(record.scholar_id)
                        for record in canonical_records
                        if record.scholar_id
                    }
                ),
                "author_pub_ids": sorted(
                    {str(record.author_pub_id) for record in canonical_records}
                ),
                "observation_ids": sorted(
                    {str(record.observation_id) for record in canonical_records}
                ),
                "observation_count": len(canonical_records),
                "first_fetched_at_utc": fetched[0] if fetched else "",
                "last_fetched_at_utc": fetched[-1] if fetched else "",
                "embedding": list(canonical_records[0].embedding),
            }
        )
    works = pandas.DataFrame(work_rows)

    observation_count = Counter(profile_publications["person_id"])
    scholar_observation_count = Counter(
        profile_publications.loc[
            profile_publications["source_type"] == "scholar", "person_id"
        ]
    )
    curated_observation_count = Counter(
        profile_publications.loc[
            profile_publications["source_type"] == "curated_verified", "person_id"
        ]
    )
    unique_work_count = {
        person_id: int(group["work_id"].nunique())
        for person_id, group in authorships.groupby("person_id")
    }
    mapped_work_count: Counter[str] = Counter()
    for row in works.itertuples(index=False):
        if not row.map_eligible:
            continue
        for person_id in {membership["person_id"] for membership in row.memberships}:
            mapped_work_count[person_id] += 1
    memberships_by_person: dict[str, list[dict[str, Any]]] = {}
    for membership in registry.memberships:
        memberships_by_person.setdefault(membership.person_id, []).append(
            {
                "department_id": membership.department_id,
                "department_title": department_titles[membership.department_id],
                "school_id": school_by_department[membership.department_id],
                "school_title": school_titles[
                    school_by_department[membership.department_id]
                ],
                "role": membership.role,
                "included": membership.included,
                "legacy_label": membership.legacy_label,
                "source_url": membership.source_url,
                "verified_at": membership.verified_at,
            }
        )
    people_rows = []
    for person in registry.people:
        primary = registry.primary_affiliation(person.person_id)
        memberships = sorted(
            memberships_by_person.get(person.person_id, []),
            key=lambda item: (item["department_id"], item["role"]),
        )
        people_rows.append(
            {
                "person_id": person.person_id,
                "display_name": person.display_name,
                "scholar_id": person.scholar_id,
                "scholar_id_source_url": person.scholar_id_source_url,
                "scholar_id_verified_at": person.scholar_id_verified_at,
                "orcid": person.orcid,
                "homepage_url": person.homepage_url,
                "notes": person.notes,
                **primary.published_fields(),
                "memberships": memberships,
                "included_department_ids": sorted(
                    {
                        membership["department_id"]
                        for membership in memberships
                        if membership["included"]
                    }
                ),
                "included_school_ids": sorted(
                    {
                        membership["school_id"]
                        for membership in memberships
                        if membership["included"]
                    }
                ),
                "publication_observation_count": observation_count.get(
                    person.person_id, 0
                ),
                "scholar_observation_count": scholar_observation_count.get(
                    person.person_id, 0
                ),
                "curated_observation_count": curated_observation_count.get(
                    person.person_id, 0
                ),
                "unique_work_count": unique_work_count.get(person.person_id, 0),
                "mapped_work_count": mapped_work_count.get(person.person_id, 0),
            }
        )
    people = pandas.DataFrame(people_rows)
    return {
        "people": people,
        "works": works,
        "authorships": authorships,
        "profile_publications": profile_publications,
    }


def table_summary(tables: Mapping[str, Any]) -> str:
    """Return a stable compact summary for receipts and tests."""

    return json.dumps(
        {name: len(frame) for name, frame in sorted(tables.items())},
        sort_keys=True,
    )
