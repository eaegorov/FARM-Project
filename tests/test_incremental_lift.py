"""Capture reuse must include old negatives on newly proposed source rows."""
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.quality.incremental_lift import (
    append_only_inputs, accumulate_incremental, measure_with_previous,
)
from tools.farm_shaper_bridge import gaussian_lift as lift


def manifest():
    return dict(source_ply=dict(sha256='a'*64), frames=[dict(image_id=0, physical_timestamp_ns=100)],
        objects=[dict(object_id=1, geometry='same', masks=[dict(image_id=0, mask='sha')])],
        split=dict(build_timestamps=['100'], heldout_timestamps=['900'],
                   objects=[dict(object_id=1, build_timestamps=['100'], heldout_timestamps=['900'])]))


def test_append_only_input_binding_and_old_object_capture_alias_rejection():
    old = manifest()
    new = deepcopy(old)
    new['frames'].append(dict(image_id=1, physical_timestamp_ns=200))
    new['objects'][0]['masks'].append(dict(image_id=1, mask='newsha'))
    new['split']['build_timestamps'].append('200')
    new['split']['objects'][0]['build_timestamps'].append('200')
    assert append_only_inputs(old, new)
    alias = deepcopy(new)
    alias['frames'][-1]['physical_timestamp_ns'] = 100
    with pytest.raises(ValueError, match='new physical captures per object'):
        append_only_inputs(old, alias)
    for path in [('frames',), ('objects',), ('source_ply',), ('split',)]:
        bad = deepcopy(new)
        if path[0] == 'frames':bad['frames'][0]['physical_timestamp_ns'] = 800
        if path[0] == 'objects':bad['objects'][0]['masks'][0]['mask'] = 'changed'
        if path[0] == 'source_ply':bad['source_ply']['sha256'] = 'b'*64
        if path[0] == 'split':bad['split']['objects'][0]['build_timestamps'] = ['200']
        with pytest.raises(ValueError):
            append_only_inputs(old, bad)


def test_new_object_capture_can_already_exist_for_another_object():
    old = manifest()
    old['frames'].append(dict(image_id=1, physical_timestamp_ns=200))
    old['split']['build_timestamps'].append('200')
    old['objects'].append(dict(object_id=2, masks=[dict(image_id=1, mask='other')]))
    old['split']['objects'].append(dict(object_id=2, build_timestamps=['200']))
    current = deepcopy(old)
    current['objects'][0]['masks'].append(dict(image_id=1, mask='additional'))
    current['split']['objects'][0]['build_timestamps'].append('200')
    assert not append_only_inputs(old, current)


@dataclass
class Object:
    object_id: int
    observations: tuple


@dataclass
class Run:
    objects: tuple
    frames: tuple
    def frame(self, iid):return self.frames[iid]


def test_cached_overlap_and_fresh_candidates_match_full_capture_aggregation(monkeypatch):
    frames = tuple(SimpleNamespace(image_id=i, physical_timestamp=str(100*(i+1))) for i in range(3))
    def objects(last):
        return tuple(Object(object_id=oid, observations=tuple(
            SimpleNamespace(image_id=i, object_id=oid) for i in range(last))) for oid in [1,2])
    old_run, new_run = Run(objects(2), frames[:2]), Run(objects(3), frames)
    def evidence(run, extended=False):
        result={}
        for obj in run.objects:
            ids=np.array(([0,1,2] if extended else [0,2]) if obj.object_id==1 else [3], np.int64)
            result[obj.object_id]=lift.ObjectEvidence(obj,ids,np.full(len(ids),.01,np.float32),len(run.frames),
                *[np.zeros(len(ids),np.float32) for _ in range(3)],
                *[np.zeros(len(ids),np.uint16) for _ in range(2)],np.zeros(len(ids),np.uint32))
        return result
    # New candidate 1 has a strong old negative, despite a new positive. Reuse
    # without measuring its old captures would silently invent clean support.
    values=np.array([[[1,0,1],[0,2,2],[1,0,1],[1,0,1]],
                     [[1,0,1],[0,1,1],[1,0,1],[1,0,1]],
                     [[1,0,1],[3,0,3],[1,0,1],[1,0,1]]],np.float32)
    decoded_calls=[]
    def decode(run,frame,by_object,cfg):
        decoded_calls.append(set(by_object))
        return {oid:{} for oid in by_object},None,[],{}
    monkeypatch.setattr(lift,'_load_view_masks',decode)
    work=[]
    def accumulate(gs,run,split,items,cfg,view_mask_loader=None):
        for obj in run.objects:
            item=items[obj.object_id]
            for obs in obj.observations:
                f=run.frame(obs.image_id)
                if f.physical_timestamp not in split['build_timestamps']:continue
                if view_mask_loader:view_mask_loader(run,f,{obj.object_id:[obs]},cfg)
                v=values[obs.image_id,item.indices]
                item.positive_weight+=v[:,0];item.negative_weight+=v[:,1];item.visible_weight+=v[:,2]
                item.positive_timestamps+=(v[:,0]>v[:,1]).astype(np.uint16)
                item.negative_timestamps+=(v[:,1]>v[:,0]).astype(np.uint16)
                work.append((obj.object_id,obs.image_id,item.indices.copy()))
        return [],dict(render_and_vjp=0.)
    monkeypatch.setattr(lift,'accumulate_build_evidence',accumulate)
    previous=evidence(old_run);old_split=dict(build_timestamps=['100','200'])
    accumulate(None,old_run,old_split,previous,{})
    full=evidence(new_run,True);split=dict(build_timestamps=['100','200','300'])
    accumulate(None,new_run,split,full,{})
    work.clear();actual=evidence(new_run,True)
    _,_,audit=accumulate_incremental(None,new_run,split,actual,{},old_run,old_split,previous)
    assert audit['reused_candidate_rows']==3 and audit['new_candidate_rows']==1
    assert decoded_calls and all(c=={1,2} for c in decoded_calls)
    for oid in full:
        for field in ('positive_weight','negative_weight','visible_weight','positive_timestamps','negative_timestamps'):
            np.testing.assert_array_equal(getattr(actual[oid],field),getattr(full[oid],field))
    assert actual[1].negative_timestamps[1]==2
    assert all(rows.tolist()==[1] for oid,iid,rows in work if iid<2)


def test_old_global_capture_adds_only_new_object_evidence(monkeypatch):
    frames = tuple(SimpleNamespace(image_id=i, physical_timestamp=str(100*(i+1))) for i in range(2))
    obs = lambda i: SimpleNamespace(image_id=i)
    original = Run((Object(1, (obs(0),)), Object(2, (obs(1),))), frames)
    current = Run((Object(1, (obs(0), obs(1))), original.objects[1]), frames)
    policy = dict(minimum_positive_weight=.012, minimum_negative_weight=.01,
                  minimum_per_timestamp_purity=.55)

    def evidence():
        return {o.object_id: lift.ObjectEvidence(o, np.array([o.object_id-1]), np.array([.01]), 2,
            *[np.zeros(1, np.float32) for _ in range(3)],
            *[np.zeros(1, np.uint16) for _ in range(2)], np.zeros(1, np.uint32))
            for o in current.objects}

    decoded = []
    def decode(run, frame, objects, cfg):
        decoded.append(set(objects))
        return {oid: {} for oid in objects}, None, [], {}
    monkeypatch.setattr(lift, '_load_view_masks', decode)
    measured = []
    def accumulate(gs, run, split, items, cfg, view_mask_loader=None):
        for obj in run.objects:
            for observation in obj.observations:
                frame = run.frame(observation.image_id)
                if frame.physical_timestamp not in split['build_timestamps']:
                    continue
                if view_mask_loader:
                    view_mask_loader(run, frame, {obj.object_id: [observation]}, cfg)
                p, n = (.3, .4) if frame.image_id == 0 else (1., 0.)
                item = items[obj.object_id]
                positive, negative = lift.strong_timestamp_votes(np.array([p]), np.array([n]), policy)
                item.positive_weight += p; item.negative_weight += n; item.visible_weight += p+n
                item.positive_timestamps += positive.astype(np.uint16)
                item.negative_timestamps += negative.astype(np.uint16)
                measured.append((obj.object_id, frame.image_id))
        return [], dict(render_and_vjp=0.)
    monkeypatch.setattr(lift, 'accumulate_build_evidence', accumulate)
    split = dict(build_timestamps=['100', '200'])
    previous = evidence(); accumulate(None, original, split, previous, {})
    measured.clear(); actual = evidence()
    _, _, audit = accumulate_incremental(None, current, split, actual, {}, original, split, previous)
    assert measured == [(1, 1)] and decoded == [{1, 2}]
    assert actual[1].positive_timestamps.tolist() == [1]
    assert actual[1].negative_timestamps.tolist() == [1]
    assert audit['new_capture_count'] == 0 and audit['new_object_capture_count'] == 1
    for field in ('positive_weight', 'negative_weight', 'visible_weight',
                  'positive_timestamps', 'negative_timestamps'):
        np.testing.assert_array_equal(getattr(actual[2], field), getattr(previous[2], field))


def test_alias_cannot_erase_old_negative_before_incremental_claims(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from farm_runtime.quality import incremental_lift, native_observations
    old = manifest()
    old['frames'].append(dict(image_id=1, physical_timestamp_ns=200))
    old['objects'][0]['masks'].append(dict(image_id=1, mask='second'))
    old['split']['build_timestamps'].append('200')
    old['split']['objects'][0]['build_timestamps'].append('200')
    new = deepcopy(old)
    new['frames'] += [dict(image_id=2, physical_timestamp_ns=100), dict(image_id=3, physical_timestamp_ns=300)]
    new['objects'][0]['masks'] += [dict(image_id=2, mask='alias'), dict(image_id=3, mask='new')]
    new['split']['build_timestamps'].append('300')
    new['split']['objects'][0]['build_timestamps'].append('300')
    # Under the actual purity threshold an alias flips old capture100 from N
    # to P. The former fallback silently admitted this row with P2/N1.
    policy = dict(minimum_positive_weight=.012, minimum_negative_weight=.01,
                  minimum_per_timestamp_purity=.55)
    _, old_n = lift.strong_timestamp_votes(np.array([.3, .3]), np.array([.4, .4]), policy)
    p, n = lift.strong_timestamp_votes(np.array([1., .3, 1.]), np.array([.4, .4, 0.]), policy)
    assert old_n.sum() == 2 and p.sum() == 2 and n.sum() == 1
    path = tmp_path / 'native.json'
    path.write_text(json.dumps(dict(input='original.json')))
    monkeypatch.setattr(incremental_lift, 'checked_file', Path)
    monkeypatch.setattr(native_observations, 'load_prepared', lambda p: (None, old['split'], old))
    monkeypatch.setattr(native_observations, 'load_evidence', lambda *a, **k: pytest.fail('must reject before erasing source history'))
    with pytest.raises(ValueError, match='old-capture aliases'):
        measure_with_previous(path, None, None, new['split'], new, {}, {}, 'exclusions_on')


def test_replacement_is_local_only_with_independent_votes_and_fixed_sources():
    from farm_runtime.quality.incremental_lift import replacement_ids

    old = dict(source_ply='sha', frames=['A', 'B'], split={'heldout_timestamps': ['B']},
               objects=[dict(object_id=i, masks=[dict(image_id=0, sha256='base')], center=[0, 0, 0])
                        for i in [3, 5]])
    new = deepcopy(old)
    new['objects'][1]['masks'][0]['sha256'] = 'updated'
    policy = dict(other_mask_negative_policy='background', positive_depth_policy='valid',
                  negative_depth_policy='valid')
    assert replacement_ids(old, new, policy) == {5}
    for key, value in [('other_mask_negative_policy', 'exclude'), ('negative_depth_policy', 'stable')]:
        with pytest.raises(ValueError, match='independent'):
            replacement_ids(old, new, {**policy, key: value})
    for key in ['source_ply', 'frames', 'split']:
        with pytest.raises(ValueError, match='shared inputs'):
            replacement_ids(old, {**new, key: None}, policy)
    new['objects'][0]['center'][0] = 1
    with pytest.raises(ValueError, match='geometry'):
        replacement_ids(old, new, policy)
