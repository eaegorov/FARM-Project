"""A prefetch must preserve source identity, errors and a single loaded value."""
import threading
import pytest
from farm_runtime.quality import confirmation_prefetch as prefetch


@pytest.fixture
def model(tmp_path, monkeypatch):
    folder = tmp_path / 'model'
    folder.mkdir()
    for name in ('cameras.bin', 'images.bin', 'points3D.bin'):
        (folder / name).write_bytes(name.encode())
    monkeypatch.setattr(prefetch, '_PENDING', None)
    return folder


def test_prefetch_is_coalesced_consumed_once_and_retains_exact_value(model, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    value, calls = object(), []

    def load(path, scale):
        calls.append((path, scale))
        entered.set()
        assert release.wait(5)
        return value

    monkeypatch.setattr(prefetch, '_load', load)
    assert prefetch.start(model, 1.)['started']
    assert entered.wait(5)
    assert prefetch.start(model, 1.)['already_pending']
    release.set()
    actual, audit = prefetch.consume(model, 1.)
    assert actual is value and audit['prefetch_used']
    assert len(calls) == 1 and prefetch._PENDING is None
    actual, audit = prefetch.consume(model, 1.)
    assert actual is value and not audit['prefetch_used'] and len(calls) == 2


def test_loader_exception_is_delivered_to_consumer(model, monkeypatch):
    def load(*_):
        raise RuntimeError('invalid native model')

    monkeypatch.setattr(prefetch, '_load', load)
    prefetch.start(model, 1.)
    with pytest.raises(RuntimeError, match='invalid native model'):
        prefetch.consume(model, 1.)
    assert prefetch._PENDING is None


def test_mutation_during_load_is_rejected(model, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def load(*_):
        entered.set()
        assert release.wait(5)
        return object()

    monkeypatch.setattr(prefetch, '_load', load)
    prefetch.start(model, 1.)
    future = prefetch._PENDING[1]
    assert entered.wait(5)
    (model / 'points3D.bin').write_bytes(b'changed source')
    release.set()
    with pytest.raises(ValueError, match='changed during prefetch'):
        future.result(timeout=5)
    with pytest.raises(ValueError, match='source or scale changed'):
        prefetch.consume(model, 1.)


def test_different_scale_cannot_reuse_prefetch(model, monkeypatch):
    monkeypatch.setattr(prefetch, '_load', lambda *_: object())
    prefetch.start(model, 1.)
    prefetch._PENDING[1].result(timeout=5)
    with pytest.raises(ValueError, match='different COLMAP prefetch'):
        prefetch.start(model, 2.)
    with pytest.raises(ValueError, match='source or scale changed'):
        prefetch.consume(model, 2.)
    assert prefetch.consume(model, 1.)[1]['prefetch_used']


@pytest.mark.parametrize('scale', [0, -1, float('nan'), float('inf')])
def test_invalid_scale_rejected_before_loading(model, scale):
    with pytest.raises(ValueError, match='positive COLMAP metric scale'):
        prefetch.start(model, scale)
