# Gregory Johnson: held whole-researcher source review

Captured 2026-10-25 for `person-gregoryjohnson-26c9645f`. This is a source
review, not a complete publication snapshot or release input. No exact Google
Scholar account or current author-maintained complete bibliography was verified.
The registry's Scholar ID remains blank.

## Identity chain

The [current CMU profile](https://www.cmu.edu/math/people/faculty/johnson.html)
identifies Gregory Johnson, Math Associate Teaching Professor, with email
`greggo@andrew.cmu.edu`, a University of Maryland PhD, and research in model
theory and abstract elementary classes. The [older CMU profile](https://www.math.cmu.edu/math/visiting_faculty/johnson.html)
uses **Greggo Johnson** with the same email and research area. The [University
of Maryland dissertation record](https://drum.lib.umd.edu/items/95910634-bbe1-4228-8bf7-b2049a005c6e)
identifies **Gregory Mitchell Johnson**, a 2008 PhD dissertation in that area,
advised by David W. Kueker. The [publisher-registered DOI metadata](https://api.crossref.org/works/10.1215%2F00294527-2010-022)
identifies a 2010 journal article with the same title and byline **Gregory M.
Johnson**. Thesis and journal article are different genres and manifestations.

The [CMU HCII conference listing](https://hcii.cmu.edu/news/cmu-festival-learning-2026)
places Gregory Johnson and John Mackey on the AIED chapter. The publisher
attributes both bylines to Carnegie Mellon. The February preprint independently
lists the same institutional affiliations, and the October preprint links
the earlier classroom studies. The publication line remains held pending
career-source reconciliation. [Publisher record](https://link.springer.com/chapter/10.1007/978-3-032-29763-1_41), [February preprint byline](https://arxiv.org/html/2602.18807v1), [October preprint](https://arxiv.org/html/2610.31481v1)

## Captured source observations

The eight attributed source observations in `source-observations-8.csv` refer
to **six provisional manifestations** across two research lineages. Neither
count represents lifetime output:

| Manifestation | Primary source | Treatment |
| --- | --- | --- |
| 2008 UMD doctoral dissertation | [UMD repository](https://drum.lib.umd.edu/items/95910634-bbe1-4228-8bf7-b2049a005c6e) | Separate thesis genre. |
| 2010 *Notre Dame Journal of Formal Logic* article | [DOI metadata](https://api.crossref.org/works/10.1215%2F00294527-2010-022) | Same title as thesis, separate journal manifestation, DOI `10.1215/00294527-2010-022`. |
| 2025 AI proof-learning preprint | [arXiv:2509.16778](https://arxiv.org/abs/2509.16778) | Earlier version of later classroom-study line. |
| February 2026 AI proof-learning preprint | [arXiv:2602.18807](https://arxiv.org/abs/2602.18807) | AIED camera-ready manuscript line. |
| AIED conference chapter | [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-032-29763-1_41), [Crossref](https://api.crossref.org/works/10.1007%2F978-3-032-29763-1_41), [CMU listing](https://hcii.cmu.edu/news/cmu-festival-learning-2026) | DOI `10.1007/978-3-032-29763-1_41`; do not count the three observations as three works. |
| October 2026 extended manuscript | [arXiv:2610.31481](https://arxiv.org/abs/2610.31481) | Explicitly says it revises and extends the February 2026 and 2025 preprints. |

Springer lists **June 27, 2026** as the first online publication date. The
publisher’s citation and copyright use **2027**, and its conference series
labels the meeting AIED 2026. Crossref gives the same June 2026 publication
date. The frozen metadata retain both dates with their distinct meanings.
[Springer citation and publication information](https://link.springer.com/chapter/10.1007/978-3-032-29763-1_41), [Crossref deposit](https://api.crossref.org/works/10.1007%2F978-3-032-29763-1_41)

## Genre and attribution holds

- The indexed 2011 JMM abstract and program identify the statistics teaching
  presentation `1067-Z1-1898` by Gregory M Johnson at Carnegie Mellon and
  Christopher S Shaw at Columbia College Chicago. The indexed abstract gives
  Johnson's CMU username. `jmm-2011-metadata.json` preserves verified meeting
  metadata. Direct retrieval of the abstract PDF returned HTTP 403.
  [JMM program](https://jointmathematicsmeetings.org/meetings/national/jmm/full_program.pdf#page=88), [Indexed JMM abstract](https://jointmathematicsmeetings.org/meetings/national/jmm/1067-z1-1898.pdf#page=1)
- The [2017 Giuga paper](https://scholar.rose-hulman.edu/rhumj/vol18/iss1/5/)
  lists Gregory Johnson as **faculty sponsor** and names four students as
  authors. It is excluded from his authored-publication set.
- An unrelated CMU computational biology Gregory R. Johnson must not be used
  to assign this Math faculty member an ORCID or Scholar ID.

Raw source responses and SHA-256 hashes are pinned in `manifest.json`. All
observations and leads are `graph_eligible=false`. Do not make publication or
coauthor edges, upload rows to the Hub, or call the six manifestations a
complete career without an exact verified Scholar account and fully paginated
profile reconciliation. A current complete author bibliography plus an
explicit exception decision would be needed if no Scholar account exists.

Run `PYTHONPATH=. uv run --extra dev python scripts/validate_gregory_johnson_source_review.py`
to check source preservation, version lineage, genre, sponsor exclusion, and
release holds.
