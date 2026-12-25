import io
import zipfile

import pytest

from krd_ai.thealgorithms import collect_archive_records


COMMIT = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"


def make_archive():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        root = f"Python-{COMMIT}/"
        archive.writestr(root + "LICENSE.md", "MIT License\nPermission is hereby granted.")
        archive.writestr(
            root + "CONTRIBUTING.md",
            "Your work will be distributed under the [MIT License](LICENSE.md) once your pull request is merged.",
        )
        archive.writestr(root + "sorts/quick_sort.py", "def quick_sort(items):\n    return sorted(items)\n")
        archive.writestr(root + "tests/test_sort.py", "def test_sort():\n    pass\n")
        archive.writestr(root + "sorts/other.py", "# SPDX-License-Identifier: GPL-3.0\nprint('reject')\n")
        archive.writestr(root + "sorts/__init__.py", "")
    return buffer.getvalue()


def test_collector_accepts_only_mit_governed_algorithm_python_files():
    records, license_text, contribution_text = collect_archive_records(
        make_archive(), "2026-12-25T10:00:00+00:00"
    )
    assert len(records) == 1
    assert records[0]["license"] == "MIT"
    assert records[0]["repository_path"] == "sorts/quick_sort.py"
    assert records[0]["repository_commit"] == COMMIT
    assert records[0]["source_url"].endswith("/sorts/quick_sort.py")
    assert b"MIT License" in license_text
    assert b"distributed under the [MIT License](LICENSE.md)" in contribution_text


def test_collector_rejects_archive_without_license_evidence():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        root = f"Python-{COMMIT}/"
        archive.writestr(root + "CONTRIBUTING.md", "No license terms here")
        archive.writestr(root + "sample.py", "print('x')")
    with pytest.raises(ValueError, match="LICENSE.md"):
        collect_archive_records(buffer.getvalue())


def test_collector_rejects_corrupt_zip():
    with pytest.raises(ValueError, match="valid ZIP"):
        collect_archive_records(b"not a zip")
