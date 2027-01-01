# Validated snapshots

The automation branch stores the source-observation Parquet snapshot and
checksum manifest here. Scholar profile rows have `source_type=scholar` and a
real Scholar fetch timestamp. The two manually verified Tetali–Erdős DOI rows
have `source_type=curated_verified`, a verification date and URLs, and no
Scholar fetch timestamp. The manifest binds the registry and curated-work file
checksums before publication. Raw snapshots contain no Hugging Face credentials
or model code.

For a held bibliography preview, repeat `--author-site-capture` once per
person and supply separate snapshot and manifest paths. The ordered
`author_site_captures` list binds each person ID, manifest filename, SHA-256,
and row count. Validation reloads every capture and verifies the exact source
rows. It rejects duplicate people, manifest filenames, and source-native IDs.

The ordinary snapshot remains schema 6. Bibliography previews use held schema 7
and require their pinned captures when validating. An earlier single-capture
preview can still use the singular manifest fields. The publisher rejects held
schema 7.
