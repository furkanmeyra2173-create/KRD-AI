# Raw training data

Place only code/text that you have permission to use here. For the initial provenance-aware format, use one JSON object per line as documented in [DATA_POLICY.md](../../docs/DATA_POLICY.md).

Required fields per record:
- `text`: source text
- `source_url`: canonical HTTPS/HTTP URL
- `license`: exact SPDX identifier from the importer's allowlist

Optional fields: `language`, `source_name`.

Never add private repositories, secrets, credentials, personal data, or code with unknown/ambiguous licensing. Raw datasets are intentionally excluded from Git.
