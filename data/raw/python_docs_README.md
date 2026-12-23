# Python documentation example source

The allowlist in `python_docs_pages.txt` contains official Python documentation pages only.

Python's official licensing page states that, starting with Python 3.8.6, examples, recipes, and other code in the documentation are dual licensed under the PSF License Version 2 and Zero-Clause BSD (0BSD). The collector declares the 0BSD option for extracted, explicitly Python-highlighted documentation examples.

Before every collection:
1. Review the current terms at https://docs.python.org/3/license.html and https://docs.python.org/3/copyright.html.
2. Keep the page allowlist narrow and review each page.
3. Run the collector at a minimum one-second interval; do not parallelize requests.
4. Review the resulting JSONL records for prompts, incomplete fragments, expected output, and unsuitable examples.
5. Run `scripts/build_corpus.py` to validate the records and produce the provenance manifest.

Run:

```bash
python scripts/collect_python_docs.py --urls data/raw/python_docs_pages.txt --output data/raw/python_docs.jsonl
python scripts/build_corpus.py --input data/raw/python_docs.jsonl --output data/processed/python_docs_corpus.txt --report data/processed/python_docs_report.json --manifest data/processed/python_docs_manifest.jsonl
```

The collector stores the exact source page URL and retrieval timestamp. The corpus builder stores source URL, declared license, language, source name, line number, and content hash in its manifest.

This is a small initial corpus for pipeline/tokenizer experiments. It is not sufficient for useful model pretraining.
