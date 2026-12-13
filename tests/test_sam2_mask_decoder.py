"""Mask provenance, source grids and fail-closed box/fallback gates."""

import json
from pathlib import Path
import numpy as np
import pytest

from farm_runtime.quality.sam2_mask_decoder import select_masks, refiner_checkpoint
from farm_runtime.quality.scene_profile import compile_plan, union_vocabulary
from farm_runtime.quality_baseline import write_json
from test_label_refinement import profile_args


def masks():
    original = np.full((2, 20, 32), -1, np.float32)
    original[0, 3:15, 3:15] = 2
    original[1, 4:18, 19:29] = 2
    return original, np.array([[2, 2, 16, 16], [18, 3, 30, 19]], np.float32)


def test_refinement_preserves_logits_grid_and_instance_order():
    original, boxes = masks()
    refined = original * .8
    after, audit = select_masks(original, refined, boxes, np.array([.9, .8]))
    assert after.shape == (2, 20, 32) and after.dtype == np.float32
    assert np.array_equal(after, refined)
    assert all(r['accepted'] for r in audit)


@pytest.mark.parametrize('bad', ['neighbor', 'spill', 'quality', 'nan', 'empty'])
def test_bad_proposal_falls_back_to_original_without_affecting_other_object(bad):
    original, boxes = masks()
    proposed = original * .8
    scores = np.array([.9, .9])
    if bad == 'neighbor': proposed[0] = original[1]
    elif bad == 'spill': proposed[0] = 1
    elif bad == 'quality': scores[0] = .2
    elif bad == 'nan': proposed[0, 5, 5] = np.nan
    else: proposed[0] = -1
    after, audit = select_masks(original, proposed, boxes, scores)
    assert not audit[0]['accepted'] and audit[1]['accepted']
    assert np.array_equal(after[0], original[0])
    assert np.array_equal(after[1], proposed[1])


def test_resolution_checkpoint_and_vocabulary_are_explicit_and_fingerprinted(tmp_path):
    args = profile_args(tmp_path)
    args.detector_resolution = 1024
    args.mask_refiner = 'sam2'
    args.vocabulary_profile = 'v2'
    with pytest.raises(ValueError, match='explicit local checkpoint'):
        compile_plan(args)
    args.sam2_checkpoint = tmp_path / 'sam2_hiera_large.pt'
    plan = compile_plan(args)
    stages = {s['id']: s for s in plan['pipeline']['stages']}
    for name in ('initial_segmentation', 'adaptive_segmentation'):
        cmd = stages[name]['command']
        assert cmd[cmd.index('--detector-resolution')+1] == '1024'
        assert cmd[cmd.index('--mask-refiner')+1] == 'sam2'
        assert str(args.sam2_checkpoint) in stages[name]['fingerprint_inputs']
    assert '--vocabulary-profile' in stages['union_vocabulary']['command']
    assert any('yoloe_object_vocabulary_v2.txt' in a for a in stages['union_vocabulary']['command'])


def test_v2_filters_structures_without_erasing_mounted_equipment(tmp_path):
    scene = tmp_path / 'scene.json'
    write_json(scene, dict(reserved_test_opened=False, categories=dict(
        objects={'concrete wall': 2, 'ceiling': 3, 'floor': 4, 'air conditioner': 5,
                 'ceiling fan': 2, 'wall cabinet': 1, 'floor scrubber': 1}, structures={'wall': 2})))
    core = Path(__file__).resolve().parents[1] / 'configs/quality/yoloe_object_vocabulary_v2.txt'
    union_vocabulary(scene, core, tmp_path / 'vocab', maximum_terms=256, ensure_person=True,
                     vocabulary_profile='v2')
    terms = (tmp_path / 'vocab/vocabulary.txt').read_text().splitlines()
    assert len(terms) <= 256 and len(terms) == len(set(terms))
    assert {'person', 'air conditioner', 'ceiling fan', 'wall cabinet', 'floor scrubber'} <= set(terms)
    assert not {'floor', 'wall', 'ceiling', 'concrete wall', 'door', 'window', 'battleship', 'road'} & set(terms)


def test_sam3_is_an_explicit_distinct_producer_in_both_discovery_stages(tmp_path):
    args = profile_args(tmp_path)
    args.mask_refiner = 'sam3'
    args.sam3_checkpoint = tmp_path / 'sam3-local'
    plan = compile_plan(args)
    for stage in plan['pipeline']['stages']:
        if stage['id'] not in ('initial_segmentation', 'adaptive_segmentation'):
            continue
        cmd = stage['command']
        assert cmd[cmd.index('--mask-refiner') + 1] == 'sam3'
        assert '--sam3-checkpoint' in cmd and '--sam2-checkpoint' not in cmd
        for name in ('model.safetensors', 'config.json', 'processor_config.json'):
            assert str(args.sam3_checkpoint / name) in stage['fingerprint_inputs']
    original, boxes = masks()
    refined, audit = select_masks(original, original, boxes, np.array([.9, .9]), producer='sam3')
    assert np.array_equal(refined, original)
    assert {r['reason'] for r in audit} == {'sam3_accepted'}


@pytest.mark.parametrize('kind,second,third', [
    ('none', 'sam2.pt', None), ('sam3', 'sam2.pt', 'sam3'),
    ('sam2', None, 'sam3'), ('sam3', None, None), ('unknown', None, None),
])
def test_incompatible_or_unused_checkpoint_is_rejected(kind, second, third):
    with pytest.raises(ValueError, match='explicit local checkpoint'):
        refiner_checkpoint(kind, second, third)
