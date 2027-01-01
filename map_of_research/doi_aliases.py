"""Reviewed links from exact Scholar observations to published-work DOIs."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .doi import DOI_PATTERN
from .io import load_json

DEFAULT_DOI_ALIASES_PATH = Path("data/curated/scholar-doi-aliases.json")
HELD_AUTHOR_SITE_DOI_ALIASES_PATH = Path(
    "data/author_sites/iyer-pego-held-doi-aliases.json"
)
DOI_ALIAS_SCHEMA_VERSION = 1
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class ReviewedPublishedDisplay:
    title: str
    year: int
    venue: str
    registry_url: str


@dataclass(frozen=True)
class ReviewedAliasTarget:
    person_id: str
    author_pub_id: str
    observation_id: str
    observed_title: str
    observed_year: int | None
    source_record_sha256: str
    capture_path: Path
    capture_sha256: str
    published_display: ReviewedPublishedDisplay | None = None


CELL_REVIEWED_SPARSE_TITLES = {
    "10.1016/j.molcel.2008.06.010": {
        "identity": ("28yZqbcAAAAJ", "28yZqbcAAAAJ:UeHWp8X0CEIC"),
        "title": "Getting the message out",
        "year": 2008,
        "evidence_urls": frozenset(
            {
                "https://www.cell.com/molecular-cell/fulltext/S1097-2765(08)00428-0",
                "https://pubmed.ncbi.nlm.nih.gov/18614041/",
                "https://doi.org/10.1016/j.molcel.2008.06.010",
            }
        ),
    },
    "10.1016/j.neuron.2017.06.006": {
        "identity": ("FXqaMl4AAAAJ", "FXqaMl4AAAAJ:UebtZRa9Y70C"),
        "title": "Constructing the External World",
        "year": 2017,
        "evidence_urls": frozenset(
            {
                "https://www.sciencedirect.com/science/article/pii/S0896627317305044",
                "https://pubmed.ncbi.nlm.nih.gov/28641104/",
                "https://doi.org/10.1016/j.neuron.2017.06.006",
            }
        ),
    },
}


@dataclass(frozen=True)
class ReviewedDoiAlias:
    doi: str
    observed_title: str
    observed_year: int | None
    relationship: str
    evidence_urls: tuple[str, ...]
    verified_at: str
    allow_short_title_region_override: bool = False
    observed_source_record_sha256: str = ""
    target_observation: ReviewedAliasTarget | None = None


def _observation_id(scholar_id: str, author_pub_id: str) -> str:
    value = f"{scholar_id}\0{author_pub_id}"
    return "observation-" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _exact_year(value: Any, expected: int | None) -> bool:
    import pandas

    if expected is None:
        return bool(pandas.isna(value))
    return bool(not pandas.isna(value) and value == expected)


def _reviewed_target(
    entry: dict[str, Any], doi: str, source_root: Path
) -> ReviewedAliasTarget:
    raw_target = entry.get("target_observation")
    if raw_target is None:
        raise ValueError("Pinned Scholar source needs a target observation")
    scholar_hash = entry.get("observed_source_record_sha256")
    if not isinstance(scholar_hash, str) or not SHA256_PATTERN.fullmatch(scholar_hash):
        raise ValueError("Reviewed target needs the pinned Scholar source record")
    if not isinstance(raw_target, dict):
        raise ValueError("Reviewed alias target must be an object")
    person_id = raw_target.get("person_id")
    author_pub_id = raw_target.get("author_pub_id")
    observation_id = raw_target.get("observation_id")
    title = raw_target.get("observed_title")
    year = raw_target.get("observed_year")
    source_hash = raw_target.get("source_record_sha256")
    capture_value = raw_target.get("capture_path")
    capture_hash = raw_target.get("capture_sha256")
    capture_path = Path(capture_value) if isinstance(capture_value, str) else Path("")
    if (
        not isinstance(person_id, str)
        or not person_id.startswith("person-")
        or not isinstance(author_pub_id, str)
        or not author_pub_id.startswith(f"author-site:{person_id}:")
        or observation_id != _observation_id("", author_pub_id)
        or not isinstance(title, str)
        or not title.strip()
        or "observed_year" not in raw_target
        or (year is not None and type(year) is not int)
        or raw_target.get("source_doi") != doi
        or not isinstance(source_hash, str)
        or not SHA256_PATTERN.fullmatch(source_hash)
        or not isinstance(capture_value, str)
        or capture_path.parts[:2] != ("data", "author_sites")
        or capture_path.suffix != ".json"
        or ".." in capture_path.parts
        or not isinstance(capture_hash, str)
        or not SHA256_PATTERN.fullmatch(capture_hash)
    ):
        raise ValueError("Reviewed alias target identity or source pin is invalid")
    display = None
    raw_display = raw_target.get("published_display")
    if raw_display is not None:
        if not isinstance(raw_display, dict):
            raise ValueError("Reviewed published display must be an object")
        display_title = raw_display.get("title")
        display_year = raw_display.get("year")
        display_venue = raw_display.get("venue")
        registry_url = raw_display.get("registry_url")
        if (
            not isinstance(display_title, str)
            or not display_title.strip()
            or type(display_year) is not int
            or not isinstance(display_venue, str)
            or not display_venue.strip()
            or not isinstance(registry_url, str)
            or urlparse(registry_url).scheme != "https"
            or not urlparse(registry_url).netloc
            or registry_url not in entry["evidence_urls"]
        ):
            raise ValueError(
                "Reviewed published display needs pinned registry evidence"
            )
        display = ReviewedPublishedDisplay(
            title=display_title,
            year=display_year,
            venue=display_venue,
            registry_url=registry_url,
        )
    return ReviewedAliasTarget(
        person_id=person_id,
        author_pub_id=author_pub_id,
        observation_id=observation_id,
        observed_title=title,
        observed_year=year,
        source_record_sha256=source_hash,
        capture_path=source_root / capture_path,
        capture_sha256=capture_hash,
        published_display=display,
    )


def _publisher_url_for_doi(url: str, doi: str) -> bool:
    parsed = urlparse(url)
    return bool(
        parsed.scheme == "https"
        and parsed.hostname == "link.springer.com"
        and parsed.path.casefold().endswith("/" + doi)
    )


def _short_title_evidence_matches(
    doi: str,
    evidence_urls: tuple[str, ...] | list[str],
    verification_urls: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """Require a publisher DOI link or the exact reviewed Cell DOI/PII chain."""

    cell_review = CELL_REVIEWED_SPARSE_TITLES.get(doi)
    if cell_review is not None:
        required_urls = cell_review["evidence_urls"]
        return required_urls.issubset(evidence_urls) and (
            verification_urls is None or required_urls.issubset(verification_urls)
        )
    return any(
        _publisher_url_for_doi(url, doi)
        and (verification_urls is None or url in verification_urls)
        for url in evidence_urls
    )


def load_doi_aliases(
    path: Path, *, allow_held_author_site: bool = False
) -> dict[tuple[str, str], ReviewedDoiAlias]:
    """Load exact, independently evidenced version links without changing raw rows."""

    source = load_json(path)
    if not isinstance(source, dict) or source.get("schema_version") != (
        DOI_ALIAS_SCHEMA_VERSION
    ):
        raise ValueError(f"Unsupported Scholar DOI-alias schema: {path}")
    entries = source.get("aliases")
    if not isinstance(entries, list):
        raise ValueError("Scholar DOI aliases must be a list")
    aliases: dict[tuple[str, str], ReviewedDoiAlias] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Scholar DOI alias must be an object")
        scholar_id = str(entry.get("scholar_id") or "").strip()
        author_pub_id = str(entry.get("author_pub_id") or "").strip()
        if not scholar_id or not author_pub_id.startswith(f"{scholar_id}:"):
            raise ValueError("Scholar DOI alias has an invalid observation identity")
        doi = str(entry.get("published_doi") or "").strip().casefold()
        if not DOI_PATTERN.fullmatch(doi):
            raise ValueError("Scholar DOI alias needs a valid published DOI")
        title = str(entry.get("observed_title") or "").strip()
        year = entry.get("observed_year")
        if (
            not title
            or "observed_year" not in entry
            or (year is not None and type(year) is not int)
        ):
            raise ValueError(
                "Scholar DOI alias needs the exact observed title and year"
            )
        relationship = str(entry.get("relationship") or "").strip()
        if relationship not in {"preprint_of", "version_of_record", "same_work"}:
            raise ValueError("Scholar DOI alias needs a supported version relationship")
        has_held_source_fields = (
            "target_observation" in entry or "observed_source_record_sha256" in entry
        )
        if not allow_held_author_site and (
            has_held_source_fields or relationship == "same_work"
        ):
            raise ValueError("Author-site DOI aliases require an explicit held preview")
        evidence_urls = entry.get("evidence_urls")
        if (
            not isinstance(evidence_urls, list)
            or len(evidence_urls) < 2
            or len(set(evidence_urls)) != len(evidence_urls)
            or any(
                not isinstance(url, str)
                or urlparse(url).scheme != "https"
                or not urlparse(url).netloc
                for url in evidence_urls
            )
        ):
            raise ValueError("Scholar DOI alias needs distinct HTTPS source URLs")
        verified_at = str(entry.get("verified_at") or "").strip()
        try:
            dt.date.fromisoformat(verified_at)
        except ValueError as error:
            raise ValueError(
                "Scholar DOI alias verified_at must use YYYY-MM-DD"
            ) from error
        short_title_override = entry.get("allow_short_title_region_override", False)
        if type(short_title_override) is not bool:
            raise ValueError("Scholar short-title override must be a boolean")
        cell_review = CELL_REVIEWED_SPARSE_TITLES.get(doi)
        if short_title_override and (
            year is None
            or (len(title) >= 30 and cell_review is None)
            or (
                cell_review is not None
                and (
                    (scholar_id, author_pub_id) != cell_review["identity"]
                    or (title, year) != (cell_review["title"], cell_review["year"])
                )
            )
            or not _short_title_evidence_matches(doi, evidence_urls)
        ):
            raise ValueError(
                "Scholar short-title override needs a short exact title, year, "
                "and reviewed publisher/identifier evidence for its DOI"
            )
        key = (scholar_id, author_pub_id)
        if key in aliases:
            raise ValueError(f"Duplicate Scholar DOI alias: {key}")
        target = (
            _reviewed_target(entry, doi, path.resolve().parents[2])
            if has_held_source_fields
            else None
        )
        if relationship == "same_work" and target is None:
            raise ValueError(
                "A same-work DOI alias requires its exact author-site target"
            )
        aliases[key] = ReviewedDoiAlias(
            doi=doi,
            observed_title=title,
            observed_year=year,
            relationship=relationship,
            evidence_urls=tuple(evidence_urls),
            verified_at=verified_at,
            observed_source_record_sha256=str(
                entry.get("observed_source_record_sha256") or ""
            ),
            target_observation=target,
            allow_short_title_region_override=short_title_override,
        )
    return aliases


def validate_doi_aliases(
    frame: Any,
    aliases: dict[tuple[str, str], ReviewedDoiAlias],
    exclusions: Any,
) -> None:
    """Fail before publication if an alias is stale or points to an excluded row."""

    for key, alias in aliases.items():
        scholar_id, author_pub_id = key
        rows = frame.loc[
            (frame["source_type"] == "scholar")
            & (frame["scholar_id"] == scholar_id)
            & (frame["author_pub_id"] == author_pub_id)
        ]
        if len(rows) != 1:
            raise ValueError(f"Scholar DOI alias must match one raw row: {key}")
        row = rows.iloc[0]
        observed_year_matches = _exact_year(row["year"], alias.observed_year)
        if row["title"] != alias.observed_title or not observed_year_matches:
            raise ValueError(f"Scholar DOI alias observed title or year changed: {key}")
        if alias.allow_short_title_region_override:
            source = urlparse(str(row.get("source_url") or ""))
            query = parse_qs(source.query)
            if (
                source.scheme != "https"
                or source.hostname != "scholar.google.com"
                or source.path != "/citations"
                or query.get("user") != [scholar_id]
                or query.get("citation_for_view") != [author_pub_id]
                or not isinstance(row.get("authors"), str)
                or not row["authors"].strip()
                or not isinstance(row.get("venue"), str)
                or not row["venue"].strip()
            ):
                raise ValueError(
                    "Scholar short-title override needs the exact citation "
                    f"and metadata: {key}"
                )
        if key in exclusions:
            raise ValueError(f"Scholar DOI alias also has a reviewed exclusion: {key}")
        source_doi = str(row.get("source_doi") or "").strip().casefold()
        if source_doi and source_doi != alias.doi:
            raise ValueError(f"Scholar DOI alias conflicts with a source DOI: {key}")
        target = alias.target_observation
        if target is None:
            continue
        source_record = row.get("source_record_json")
        if (
            not isinstance(source_record, str)
            or hashlib.sha256(source_record.encode("utf-8")).hexdigest()
            != alias.observed_source_record_sha256
        ):
            raise ValueError(f"Scholar DOI alias source record changed: {key}")
        target_rows = frame.loc[
            (frame["source_type"] == "author_site")
            & (frame["person_id"] == target.person_id)
            & (frame["author_pub_id"] == target.author_pub_id)
        ]
        if len(target_rows) != 1:
            raise ValueError(f"Scholar DOI alias needs one exact target row: {key}")
        target_row = target_rows.iloc[0]
        if (
            _observation_id("", target.author_pub_id) != target.observation_id
            or target_row["title"] != target.observed_title
            or not _exact_year(target_row["year"], target.observed_year)
            or str(target_row.get("source_doi") or "").strip().casefold() != alias.doi
        ):
            raise ValueError(f"Scholar DOI alias target identity changed: {key}")
        target_record = target_row.get("source_record_json")
        if (
            not isinstance(target_record, str)
            or hashlib.sha256(target_record.encode("utf-8")).hexdigest()
            != target.source_record_sha256
        ):
            raise ValueError(f"Scholar DOI alias target source record changed: {key}")
        display = target.published_display
        if display is not None:
            import json

            review = json.loads(target_record).get("doi_review", {})
            if (
                review.get("doi") != alias.doi
                or review.get("publisher_title") != display.title
                or review.get("publisher_year") != display.year
                or review.get("publisher_registry_url") != display.registry_url
            ):
                raise ValueError(f"Scholar DOI alias published display changed: {key}")
        capture = target.capture_path
        if (
            not capture.is_file()
            or hashlib.sha256(capture.read_bytes()).hexdigest() != target.capture_sha256
        ):
            raise ValueError(f"Scholar DOI alias target capture changed: {key}")
