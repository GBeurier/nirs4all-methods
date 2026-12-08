"""Check that Pages packing preserves the sealed replay data."""

import gzip
from pathlib import Path

import pytest

from scripts import pack_methods_pages


def make_site(site: Path) -> tuple[Path, Path]:
    site.mkdir()
    page = site / "pipeline-replay.html"
    page.write_text('<main id="pipeline-replay"></main>', encoding="utf-8")
    archive = site / "_static" / "pipeline-preview" / "method" / "binding.n4a"
    archive.parent.mkdir(parents=True)
    return page, archive


def test_replay_archives_can_be_restored_to_the_reviewed_bytes(tmp_path):
    reviewed = tmp_path / "reviewed.n4a"
    contents = b"sealed n4a payload" * 100
    reviewed.write_bytes(contents)
    page, archive = make_site(tmp_path / "site")
    archive.hardlink_to(reviewed)
    receipt = archive.with_name("spectral-hosts.json")
    receipt_bytes = b'{"comparison":"reviewed"}'
    receipt.write_bytes(receipt_bytes)
    receipt.with_suffix(".json.gz").write_bytes(b"interrupted previous build")
    index = archive.parent.parent / "index.json"
    index.write_text("{}", encoding="utf-8")
    runtime_index = archive.parent.parent / "runtimes" / "index.json"
    runtime_index.parent.mkdir()
    runtime_index.write_text("{}", encoding="utf-8")
    cache = page.parent / ".doctrees"
    cache.mkdir()
    (cache / "environment.pickle").write_bytes(b"Sphinx cache")

    original_bytes, packed_size = pack_methods_pages.pack_site(tmp_path / "site")

    assert original_bytes == len(contents) + len(receipt_bytes)
    assert packed_size < pack_methods_pages.PAGES_LIMIT
    assert gzip.decompress(archive.with_suffix(".n4a.gz").read_bytes()) == contents
    assert reviewed.read_bytes() == contents
    assert not archive.exists()
    assert gzip.decompress(receipt.with_suffix(".json.gz").read_bytes()) == receipt_bytes
    assert not receipt.exists()
    assert index.is_file()
    assert runtime_index.is_file()
    assert not cache.exists()
    assert 'data-archive-encoding="gzip"' in page.read_text(encoding="utf-8")
    assert 'data-receipt-encoding="gzip"' in page.read_text(encoding="utf-8")


def test_oversized_site_keeps_the_unpacked_page_and_archives(tmp_path, monkeypatch):
    site = tmp_path / "site"
    page, archive = make_site(site)
    archive.write_bytes(b"sealed archive")
    monkeypatch.setattr(pack_methods_pages, "PAGES_LIMIT", 1)

    with pytest.raises(ValueError, match="exceeds the GitHub Pages limit"):
        pack_methods_pages.pack_site(site)

    assert archive.read_bytes() == b"sealed archive"
    assert 'data-archive-encoding="gzip"' not in page.read_text(encoding="utf-8")
