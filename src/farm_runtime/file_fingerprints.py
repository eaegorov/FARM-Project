"""Run-scoped reuse of complete SHA256 for large, unchanged local files.

The first lookup hashes every byte. Subsequent processes must match device,
inode, size, mtime, ctime and a fresh sampled hash. Final exports force a complete
read again. A cache directory belongs to one run, not to the model/data store.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile


def _identity(path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def _sample(path, size):
    span = min(size, 1024 * 1024)
    offsets = sorted({0, max(0, (size - span) // 2), max(0, size - span)})
    digest = hashlib.sha256(b'farm.run-file-sample.v1\0' + struct.pack('<Q', size))
    with path.open('rb') as stream:
        for offset in offsets:
            stream.seek(offset)
            digest.update(struct.pack('<Q', offset))
            digest.update(stream.read(span))
    return digest.hexdigest()


def sampled_file_state(path):
    """Mutation guard for an already loaded process-local resource, not a SHA.

    This does not replace ingress/export content verification. It binds the
    current device/inode/timestamps and fresh samples around a local load.
    """
    path = Path(path).resolve(strict=True)
    before = _identity(path)
    sample = _sample(path, before[2])
    if _identity(path) != before:
        raise ValueError(f'input changed while sampling: {path}')
    return dict(path=str(path), identity=before, sampled_sha256=sample)


def local_model_state(path):
    """Stamp local inference assets for process reuse, not content provenance."""
    path = Path(path).resolve(strict=True)
    assets = sorted([
        *(p for p in path.iterdir() if p.is_file()
          and p.suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja')),
        *(p for p in (path / 'chat_templates').glob('*.jinja') if p.is_file()),
    ])
    if not any(p.suffix == '.safetensors' for p in assets):
        raise ValueError('local model weights required for process reuse')
    return dict(path=str(path), assets=[dict(name=p.relative_to(path).as_posix(),
                                           **sampled_file_state(p)) for p in assets])


def file_sha256(path, *, cache_dir=None, force_full=False, chunk_bytes=8 * 1024 * 1024):
    path = Path(path)
    before = _identity(path)
    if chunk_bytes < 1:
        raise ValueError('positive hash chunk size required')
    cache_path, sample = None, None
    if cache_dir is not None and before[2] >= 64 * 1024 * 1024:
        cache_path = Path(cache_dir) / (hashlib.sha256(os.fsencode(path.absolute())).hexdigest() + '.json')
        sample = _sample(path, before[2])
        try:
            record = json.loads(cache_path.read_text())
        except (OSError, ValueError):
            record = {}
        if (not force_full and isinstance(record, dict)
                and record.get('schema') == 'farm.run-file-sha256.v1'
                and record.get('path') == str(path.absolute())
                and record.get('identity') == before and record.get('sampled_sha256') == sample
                and isinstance(record.get('sha256'), str)
                and re.fullmatch('[a-f0-9]{64}', record['sha256'])):
            if _identity(path) != before:
                raise ValueError(f'input changed while sampling: {path}')
            return record['sha256']
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b''):
            digest.update(chunk)
    if _identity(path) != before:
        raise ValueError(f'input changed while hashing: {path}')
    result = digest.hexdigest()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(schema='farm.run-file-sha256.v1', path=str(path.absolute()),
                      identity=before, sampled_sha256=sample, sha256=result)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=cache_path.parent,
                                             prefix='.fingerprint-', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(record, stream, sort_keys=True)
                stream.write('\n')
            os.replace(temporary, cache_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return result
