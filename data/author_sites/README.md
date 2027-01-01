# Author-owned bibliography capture

This lane stores a public page capture and exact entry extraction when no Google
Scholar account is verified. It is separate from `curated_verified` DOI records
and from Scholar caches. The `author_site` source label preserves that boundary.

`gautam-iyer-2026-10-25.html` is the exact 163,654-byte author page. Its companion
JSON pins the page SHA-256, extraction CSV, linked DOI audit, and separate
unlinked DOI audit SHA-256 values, person identity, page selector, 47 expected
entries, 20 reviewed linked DOIs, three independently reviewed unlinked DOIs,
and one thesis classification. The raw author title, year, venue, links, and
byline stay in `source_record_json`. The three added DOI reviews are explicitly
marked `independently_verified_unlinked`; their original author-page DOI fields
remain blank. Normalized year uses the reviewed publisher publication year.
The other 24 entries without reviewed DOIs keep the author-listed year. Blank
venues remain blank.

Snapshot building requires `--author-site-capture` explicitly. The held
snapshot marks all 47 rows `author_site`, leaves Scholar ID and fetch time
empty, and pins the capture manifest checksum. The ordinary source remains
schema 6 and the publisher rejects schema 7. The original Iyer manifest
still validates with its 20 directly linked DOIs.

[Iyer and Pego's held DOI aliases](iyer-pego-held-doi-aliases.json) link eight
Scholar observations to seven exact Iyer source rows. Use the held preview
option on `load_doi_aliases`, then validate all alias rows against the
snapshot before building local tables. The standard publisher loads the
release manifest without this option and rejects held author-site aliases.

`theresa-anderson-2026-10-25.json` separately pins all 42 entries in Theresa
Anderson's CMU hosted "Publications and preprints" section, the exact source
HTML and extraction CSV, her linked August 2026 CV PDF, a one-to-one 42-entry
CV crosswalk, and a reviewed title/byline/genre index. The six source/CV title
differences remain visible in the original wording; no canonical publisher
title or DOI is inferred from an unlinked citation. Five newest entries have
no source-supported year. Entry 30 uses the linked CV's explicit 2020 year.
Entry 5 is an appendix by Anderson and Lemke Oliver to a Kim article; Kim is
not asserted as their coauthor. Entry 11 is a personal essay and entry 37 a
thesis. These three are labeled with non-publication output types and cannot
form collaboration links. No external coauthors are inferred from the
bibliography's free-text bylines.

The loader exposes all 42 only when the manifest is explicitly passed to
`--author-site-capture`. It preserves the exact source citation, CV wording,
raw links, and review record in `source_record_json`. Its citation counts are
unknown, Scholar IDs and fetch times are empty, and the publisher still rejects
all `author_site` snapshots. The capture establishes completeness of the
displayed author page and current CV, not independently exhaustive career
coverage or a Google Scholar profile.

The snapshot CLI accepts repeated `--author-site-capture` arguments. Each
capture is loaded once, ordered by person ID, and bound in the snapshot
manifest by person, filename, SHA-256, and exact expected row count. The
combined Iyer and Anderson source preview has 89 `author_site` rows, while
the publisher still rejects this source type. A single Path API argument and
legacy one-capture manifests remain valid with their exact pinned sources.
