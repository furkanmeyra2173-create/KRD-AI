# Raw training data

Place only code/text that you have permission to use here. For the provenance-aware format, use one JSON object per line as documented in [DATA_POLICY.md](../../docs/DATA_POLICY.md).

Required fields per record:
- `text`: source text
- `source_url`: canonical HTTPS URL for the actual source
- `license`: exact SPDX identifier from the importer's allowlist

Optional fields: `language`, `source_name`.

The build step writes a row-level provenance manifest beside the processed corpus. Keep source archives, original license notices, and attribution records outside the generated text corpus when required by the source license.

Never add private repositories, secrets, credentials, personal data, or code with unknown/ambiguous licensing. Raw downloaded datasets are intentionally excluded from Git. The importer checks declared metadata only; it cannot prove that a source URL or license declaration is truthful.
