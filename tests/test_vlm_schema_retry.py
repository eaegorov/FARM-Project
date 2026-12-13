"""A bounded retry cannot approve invalid data or discard the initial failure."""
import json
from types import SimpleNamespace
import pytest
from farm_runtime.semantic_refinement import retry_invalid_answer
from farm_runtime.quality.scene_vocabulary import validate_vocabulary


def answer(count):
    return json.dumps(dict(views=[dict(image_id=7, objects=[f'category {i}' for i in range(count)],
                                      structures=[], transient=[])]))


def test_valid_response_does_not_repeat_or_change_anything():
    response=dict(raw=answer(1),parsed={'valid':True},seconds=.5)
    assert retry_invalid_answer(None,None,response,None,max_new_tokens=700) is response


@pytest.mark.parametrize('count,accepted', [(25,True),(26,False)])
def test_retry_retains_raw_failure_cost_limits_and_exact_original_images(count,accepted):
    original=dict(raw=answer(33),parsed=None,validation_error='invalid category list',seconds=1.,input_tokens=10,output_tokens=20,batch_seconds=4.)
    request=dict(prompt='at most 25 categories',images=[object()],image_ids=[7])
    calls=[]
    def ask(prompt,images,ids,validator,**kwargs):
        calls.append((prompt,images,ids,kwargs))
        assert images is request['images'] and ids is request['image_ids']
        raw=answer(count)
        try:parsed,error=validator(raw,ids),None
        except ValueError as exc:parsed,error=None,str(exc)
        return dict(raw=raw,parsed=parsed,validation_error=error,seconds=2.,input_tokens=12,output_tokens=21)
    result=retry_invalid_answer(SimpleNamespace(ask=ask),request,original,validate_vocabulary,max_new_tokens=700)
    assert len(calls)==1 and calls[0][3]==dict(max_new_tokens=700)
    assert (result['parsed'] is not None)==accepted
    assert result['schema_retry']['original_response'] is original
    assert result['schema_retry']['recovered']==accepted
    assert original['raw']==answer(33) and original['parsed'] is None
    assert result['seconds']==3. and result['total_input_tokens']==22 and result['total_output_tokens']==41
    assert result['raw']==answer(count)  # No truncation or synthesized normalization.
    with pytest.raises(ValueError):validate_vocabulary(original['raw'],[7])
