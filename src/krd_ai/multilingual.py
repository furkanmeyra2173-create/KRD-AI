"""Collect small, provenance-tracked multilingual text data for KRD AI.

Project Gutenberg texts are accepted only when their catalog page explicitly
states US public-domain status and the curated original author's death year is before 1956.
This is a conservative screening rule for the selected classic authors, not legal
advice or a blanket guarantee for every jurisdiction.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

BOOKS = [
    {"ebook_id": 1342, "title": "Pride and Prejudice", "author": "Jane Austen", "death_year": 1817, "language": "en"},
    {"ebook_id": 1661, "title": "The Adventures of Sherlock Holmes", "author": "Arthur Conan Doyle", "death_year": 1930, "language": "en"},
    {"ebook_id": 2229, "title": "Faust: Der Tragödie erster Teil", "author": "Johann Wolfgang von Goethe", "death_year": 1832, "language": "de"},
    {"ebook_id": 2230, "title": "Faust: Der Tragödie zweiter Teil", "author": "Johann Wolfgang von Goethe", "death_year": 1832, "language": "de"},
]
PG_LICENSE = "LicenseRef-PG-US-PD"
PG_ROOT = "https://www.gutenberg.org"


def extract_gutenberg_text(raw: str, catalog_text: str) -> tuple[str, str]:
    """Return (body, header); require markers and catalog copyright metadata."""
    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        raw, flags=re.IGNORECASE | re.DOTALL,
    )
    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        raw, flags=re.IGNORECASE | re.DOTALL,
    )
    if not start or not end or end.start() <= start.end():
        raise ValueError("Project Gutenberg start/end markers were not found")
    header = raw[:start.start()]
    if not re.search(r"public domain in the usa", catalog_text, re.I):
        raise ValueError("Gutenberg catalog page does not state 'Public domain in the USA'")
    return raw[start.end():end.start()].strip(), header


def split_paragraphs(text: str, max_chars: int = 3000) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", normalized)]
    result: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) < 100:
            continue
        while len(paragraph) > max_chars:
            cut = paragraph.rfind(" ", 0, max_chars + 1)
            if cut < max_chars // 2:
                cut = max_chars
            piece = paragraph[:cut].strip()
            if len(piece) >= 100:
                result.append(piece)
            paragraph = paragraph[cut:].strip()
        if len(paragraph) >= 100:
            result.append(paragraph)
    return result


def fetch_book(book: dict, delay: float = 1.0) -> tuple[str, str, str]:
    ebook_id = int(book["ebook_id"])
    page_url = f"{PG_ROOT}/ebooks/{ebook_id}"
    text_url = f"{PG_ROOT}/cache/epub/{ebook_id}/pg{ebook_id}.txt"
    request = Request(text_url, headers={"User-Agent": "KRD-AI-Research/0.1 (dataset provenance contact: repository owner)"})
    page_request = Request(page_url, headers={"User-Agent": "KRD-AI-Research/0.1"})
    with urlopen(page_request, timeout=45) as response:
        page_final_url = response.geturl()
        if not page_final_url.startswith(PG_ROOT + "/"):
            raise ValueError(f"Unexpected catalog redirect host for ebook {ebook_id}")
        catalog_html = response.read(2 * 1024 * 1024 + 1).decode("utf-8", errors="strict")
    if len(catalog_html) > 2 * 1024 * 1024:
        raise ValueError(f"Catalog page for ebook {ebook_id} exceeds 2 MiB")
    catalog_text = re.sub(r"<[^>]+>", " ", catalog_html)
    catalog_text = re.sub(r"\s+", " ", catalog_text)

    with urlopen(request, timeout=45) as response:
        final_url = response.geturl()
        if not final_url.startswith(PG_ROOT + "/"):
            raise ValueError(f"Unexpected redirect host for ebook {ebook_id}")
        raw_bytes = response.read(10 * 1024 * 1024 + 1)
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise ValueError(f"Ebook {ebook_id} exceeds 10 MiB")
    raw = raw_bytes.decode("utf-8-sig", errors="strict")
    body, header = extract_gutenberg_text(raw, catalog_text)
    if delay:
        time.sleep(delay)
    return body, header, page_url


def collect(turkish_seed: Path, output: Path, evidence_path: Path, delay: float = 1.0) -> dict:
    records: list[dict] = []
    evidence: list[dict] = []
    retrieved_at = datetime.now(timezone.utc).isoformat()

    for book in BOOKS:
        if int(book["death_year"]) > 1955:
            raise ValueError(f"Author death year is not within the project's conservative cutoff: {book}")
        body, header, page_url = fetch_book(book, delay=delay)
        chunks = split_paragraphs(body)
        if not chunks:
            raise ValueError(f"No usable paragraphs extracted from ebook {book['ebook_id']}")
        text_url = f"{PG_ROOT}/cache/epub/{book['ebook_id']}/pg{book['ebook_id']}.txt"
        for index, chunk in enumerate(chunks):
            records.append({
                "text": chunk,
                "source_url": text_url,
                "license": PG_LICENSE,
                "language": book["language"],
                "source_name": f"Project Gutenberg #{book['ebook_id']} — {book['title']}",
                "retrieved_at": retrieved_at,
                "author_death_year": int(book["death_year"]),
                "rights_basis": "Project Gutenberg catalog page states public domain in the USA; curated original author died before 1956.",
                "source_record": index,
            })
        evidence.append({
            **book,
            "landing_page": page_url,
            "text_url": text_url,
            "header_excerpt": header[:1200],
            "public_domain_us_catalog_verified": True,
            "author_death_year_cutoff_passed": True,
            "paragraph_records": len(chunks),
        })

    if not turkish_seed.is_file():
        raise FileNotFoundError(f"Original Turkish seed file not found: {turkish_seed}")
    seed_text = turkish_seed.read_text(encoding="utf-8")
    seed_url = "https://github.com/furkanmeyra2173-create/KRD-AI/blob/main/data/seed/turkish_original.txt"
    seed_chunks = [part.strip() for part in re.split(r"\n\s*\n", seed_text) if len(part.strip()) >= 80]
    if len(seed_chunks) < 20:
        raise ValueError("Turkish original seed must contain at least 20 substantial paragraphs")
    for index, chunk in enumerate(seed_chunks):
        records.append({
            "text": chunk,
            "source_url": seed_url,
            "license": "CC0-1.0",
            "language": "tr",
            "source_name": "KRD AI original Turkish seed texts",
            "retrieved_at": retrieved_at,
            "rights_basis": "Original text authored for KRD AI and dedicated to CC0-1.0.",
            "source_record": index,
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps({
        "retrieved_at": retrieved_at,
        "record_count": len(records),
        "language_counts": {lang: sum(1 for row in records if row["language"] == lang) for lang in ("tr", "en", "de")},
        "gutenberg_books": evidence,
        "turkish_seed": {"source": seed_url, "license": "CC0-1.0", "paragraph_records": len(seed_chunks)},
        "limitations": [
            "Project Gutenberg's catalog copyright status is US-specific; the selected original authors died before 1956, but this is not legal advice.",
            "The Turkish portion is a small original seed, not a broad Turkish-language corpus.",
            "This collector does not claim the resulting dataset is balanced or sufficient for high capability."
        ]
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"record_count": len(records), "language_counts": {lang: sum(1 for row in records if row["language"] == lang) for lang in ("tr", "en", "de")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turkish-seed", default="data/seed/turkish_original.txt")
    parser.add_argument("--output", default="/tmp/multilingual_records.jsonl")
    parser.add_argument("--evidence", default="/tmp/multilingual_evidence.json")
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    result = collect(Path(args.turkish_seed), Path(args.output), Path(args.evidence), args.delay)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
