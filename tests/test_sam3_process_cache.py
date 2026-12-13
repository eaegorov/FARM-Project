"""SAM3 reuse stays opt-in and cannot cross changed inference assets."""
import os

import pytest

from farm_runtime.quality import sam2_mask_decoder as masks


def test_sam3_cache_is_opt_in_and_tracks_weights_and_processor(tmp_path, monkeypatch):
    monkeypatch.setattr(masks, '_PROCESS_SAM3', None)
    weight = tmp_path / 'model.safetensors'
    weight.write_bytes(b'original')
    processor = tmp_path / 'processor_config.json'
    processor.write_text('{}')
    calls = []

    def load(path):
        components = object(), object(), {}
        calls.append(components)
        return components

    monkeypatch.setattr(masks, '_load_sam3_components', load)
    monkeypatch.delenv('FARM_PROCESS_MODEL_CACHE', raising=False)
    first, hit = masks._sam3_components(tmp_path)
    assert not hit
    second, hit = masks._sam3_components(tmp_path)
    assert not hit and first[1] is not second[1] and len(calls) == 2
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    first, hit = masks._sam3_components(tmp_path)
    assert not hit
    second, hit = masks._sam3_components(tmp_path)
    assert hit and second is first and len(calls) == 3
    before = weight.stat()
    weight.write_bytes(b'mutated!')
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    changed, hit = masks._sam3_components(tmp_path)
    assert not hit and changed is not first and len(calls) == 4
    processor.write_text('{"changed":true}')
    assert not masks._sam3_components(tmp_path)[1] and len(calls) == 5


def test_sam3_mutation_during_load_is_rejected_without_caching(tmp_path, monkeypatch):
    monkeypatch.setattr(masks, '_PROCESS_SAM3', None)
    monkeypatch.setenv('FARM_PROCESS_MODEL_CACHE', '1')
    weight = tmp_path / 'model.safetensors'
    weight.write_bytes(b'original')

    def load(path):
        weight.write_bytes(b'mutated!')
        return object(), object(), {}

    monkeypatch.setattr(masks, '_load_sam3_components', load)
    with pytest.raises(ValueError, match='changed while loading'):
        masks._sam3_components(tmp_path)
    assert masks._PROCESS_SAM3 is None
