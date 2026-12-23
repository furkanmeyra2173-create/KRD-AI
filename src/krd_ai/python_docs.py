"""Collect explicitly marked Python examples from official Python documentation."""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DOCS_HOST = "docs.python.org"
USER_AGENT = "KRD-AI-Research/0.1 (documentation-example-corpus; respectful low-rate fetch)"
MAX_PAGE_BYTES = 8 * 1024 * 1024


def validate_docs_url(url: str) -> bool:
    """Accept only HTTPS pages on the official Python documentation host."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == DOCS_HOST
        and parsed.path.startswith("/3")
        and not parsed.username
        and not parsed.password
    )


class PythonExampleParser(HTMLParser):
    """Extract preformatted blocks nested inside explicitly Python-highlighted docs blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._python_depth = 0
        self._pre_depth = 0
        self._current: list[str] | None = None
        self.examples: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        classes = set((attrs_dict.get("class") or "").split())
        if tag == "div" and any(
            item in classes for item in {"highlight-python", "highlight-python3"}
        ):
            self._python_depth += 1
        if tag == "pre" and self._python_depth and self._current is None:
            self._pre_depth = 1
            self._current = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre" and self._current is not None:
            value = "".join(self._current).strip()
            if value and not self._looks_like_interactive_session(value):
                self.examples.append(value)
            self._current = None
            self._pre_depth = 0
        elif tag == "div" and self._python_depth:
            self._python_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current.append(data)

    @staticmethod
    def _looks_like_interactive_session(value: str) -> bool:
        return any(
            re.match(r"^\s*(>>>|\.\.\.)", line)
            for line in value.splitlines()
        )


def extract_python_examples(html: str) -> list[str]:
    parser = PythonExampleParser()
    parser.feed(html)
    parser.close()
    return parser.examples


def fetch_page(url: str, timeout: int = 20) -> str:
    if not validate_docs_url(url):
        raise ValueError(f"URL is outside the official Python docs allowlist: {url}")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        final_url = response.geturl()
        if not validate_docs_url(final_url):
            raise ValueError(f"Unexpected redirect outside Python docs: {final_url}")
        payload = response.read(MAX_PAGE_BYTES + 1)
        if len(payload) > MAX_PAGE_BYTES:
            raise ValueError(f"Documentation page exceeds {MAX_PAGE_BYTES} bytes: {url}")
        charset = response.headers.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def collect_pages(urls: list[str], output_path: str | Path, delay_seconds: float = 1.0) -> int:
    """Fetch allowlisted documentation pages and write 0BSD code-example records."""
    if delay_seconds < 1.0:
        raise ValueError("Use at least a one-second delay between requests.")
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    retrieved_at = datetime.now(timezone.utc).isoformat()

    for index, url in enumerate(urls):
        if not validate_docs_url(url):
            raise ValueError(f"Rejected non-documentation URL: {url}")
        if index:
            time.sleep(delay_seconds)
        html = fetch_page(url)
        for example in extract_python_examples(html):
            normalized = example.strip()
            if normalized in seen:
                continue
            seen.add(normalized)
            records.append({
                "text": normalized,
                "source_url": url,
                "license": "0BSD",
                "language": "python",
                "source_name": "Python official documentation",
                "retrieved_at": retrieved_at,
            })

    if not records:
        raise ValueError("No explicitly Python-highlighted examples were found.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", required=True, help="Text file with one official docs URL per line")
    parser.add_argument("--output", default="data/raw/python_docs.jsonl")
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    urls = [
        line.strip()
        for line in Path(args.urls).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    try:
        count = collect_pages(urls, args.output, args.delay)
    except (OSError, URLError, ValueError) as error:
        parser.error(str(error))
    print(f"Collected {count} unique Python examples into {args.output}")


if __name__ == "__main__":
    main()
