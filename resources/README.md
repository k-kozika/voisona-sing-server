# Singer kana resource

`singer-japanese.table` is an unchanged copy of VoiSona Singer's
`japanese.utf_8.table`. The server embeds it at build time and uses the
longest matching UTF-8 prefix to look up kana. The vowel, closure and
long-vowel settings come from Singer's `japanese.utf_8.conf`.

SHA-256: `892699d0e7fa04e64d7a7a08310e6585909753b986ba4130c18b69dc141dab28`.

## Talk resources

Run `uv run scripts/download_models.py --dictionary-only` to generate the
number tables and label template at download time. These files live inside
the dictionary's `frontend/` directory. Only the Singer table is embedded.
See the [setup instructions](../docs/downloads.md#japanese-dictionary).
