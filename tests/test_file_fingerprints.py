"""Run cache must rehash mutations/replacements and final exports in full."""
import hashlib
import json
import os
from pathlib import Path

from farm_runtime.file_fingerprints import file_sha256


def large_file(tmp_path):
    path = tmp_path / 'input.ply'
    with path.open('wb') as stream:
        stream.truncate(64 * 1024 * 1024)
    return path


def test_cache_reuses_complete_hash_but_forced_final_read_ignores_cache(tmp_path):
    path = large_file(tmp_path)
    cache = tmp_path / 'run-cache'
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert file_sha256(path, cache_dir=cache) == expected
    entry, = cache.glob('*.json')
    stat = entry.stat()
    assert file_sha256(path, cache_dir=cache) == expected
    assert entry.stat().st_mtime_ns == stat.st_mtime_ns
    record = json.loads(entry.read_text())
    record['sha256'] = '0' * 64
    entry.write_text(json.dumps(record))
    assert file_sha256(path, cache_dir=cache, force_full=True) == expected
    assert json.loads(entry.read_text())['sha256'] == expected
    assert not list(cache.glob('.fingerprint-*'))


def test_same_size_mutation_with_restored_mtime_and_replacement_invalidate(tmp_path):
    path = large_file(tmp_path)
    cache = tmp_path / 'run-cache'
    before = path.stat()
    original = file_sha256(path, cache_dir=cache)
    # Outside all sampled blocks: ctime must invalidate even if mtime is restored.
    with path.open('r+b') as stream:
        stream.seek(8 * 1024 * 1024)
        stream.write(b'changed')
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed = file_sha256(path, cache_dir=cache)
    assert changed != original and changed == hashlib.sha256(path.read_bytes()).hexdigest()
    replacement = tmp_path / 'new.ply'
    with replacement.open('wb') as stream:
        stream.truncate(before.st_size)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, path)
    assert file_sha256(path, cache_dir=cache) == original


def test_bad_cache_and_new_run_recompute_and_small_files_never_cache(tmp_path):
    path = large_file(tmp_path)
    cache = tmp_path / 'run-cache'
    expected = file_sha256(path, cache_dir=cache)
    entry, = cache.glob('*.json')
    for bad in ['[', '[]', '{}', '{"sha256": "bad"}']:
        entry.write_text(bad)
        assert file_sha256(path, cache_dir=cache) == expected
        assert json.loads(entry.read_text())['schema'] == 'farm.run-file-sha256.v1'
    other = tmp_path / 'other-run'
    assert file_sha256(path, cache_dir=other) == expected
    assert list(other.glob('*.json'))
    small = tmp_path / 'small'
    small.write_bytes(b'current')
    assert file_sha256(small, cache_dir=other) == hashlib.sha256(b'current').hexdigest()
    assert len(list(other.glob('*.json'))) == 1
