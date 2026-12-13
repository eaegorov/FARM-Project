"""Run-local file hashing must preserve the complete stage fingerprint contract."""
import os
from types import SimpleNamespace

from farm_runtime import orchestrator


def test_parent_stage_fingerprint_matches_full_hash_and_rechecks_mutations(tmp_path, monkeypatch):
    source = tmp_path / 'scene.ply'
    with source.open('wb') as stream:
        stream.truncate(64 * 1024 * 1024)
    cache = tmp_path / 'run-cache'
    resolved = SimpleNamespace(stage=SimpleNamespace(id='lift', fingerprint_mode='content'),
        command=('python', '-c', 'pass'), cwd=tmp_path,
        env={'FARM_RUN_FINGERPRINT_CACHE': str(cache)}, env_hashes={'cache': 'bound'},
        fingerprint_inputs=(source,), outputs=(), pass_json=())
    runner = object.__new__(orchestrator.RunOrchestrator)
    runner.plan = SimpleNamespace(config_sha256='same-config')
    original = orchestrator.fingerprint_path

    def full_reference(path, mode, **kwargs):
        return original(path, mode)

    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, 'fingerprint_path', full_reference)
        expected = runner._stage_fingerprint(resolved, {})
    assert runner._stage_fingerprint(resolved, {}) == expected
    entry, = cache.glob('*.json')
    stamp = entry.stat().st_mtime_ns
    assert runner._stage_fingerprint(resolved, {}) == expected
    assert entry.stat().st_mtime_ns == stamp

    # Mutation is deliberately outside sampled blocks; restored mtime cannot
    # hide the changed ctime from the run-local cache.
    before = source.stat()
    with source.open('r+b') as stream:
        stream.seek(8 * 1024 * 1024)
        stream.write(b'changed source')
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    actual = runner._stage_fingerprint(resolved, {})
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, 'fingerprint_path', full_reference)
        assert actual == runner._stage_fingerprint(resolved, {})
    assert actual != expected


def test_source_directories_and_symlinks_keep_original_full_fingerprints(tmp_path):
    directory = tmp_path / 'source'
    directory.mkdir()
    source = directory / 'code.py'
    source.write_bytes(b'original code')
    alias = tmp_path / 'alias'
    alias.symlink_to(source)

    def forbidden(path):
        raise AssertionError('directory/source-tree hashing must remain complete')

    before = orchestrator.fingerprint_path(directory, 'content')
    assert orchestrator.fingerprint_path(directory, 'content', file_hasher=forbidden) == before
    assert orchestrator.fingerprint_path(alias, 'content', file_hasher=forbidden) == {
        'path': str(alias), 'kind': 'symlink', 'target': str(source)}
    source.write_bytes(b'changed code')
    assert orchestrator.fingerprint_path(directory, 'content', file_hasher=forbidden) != before
