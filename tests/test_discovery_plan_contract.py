from types import SimpleNamespace

from PIL import Image
import pytest

from farm_runtime.quality.discovery import predictor_parity, validate_inference_plan
from farm_runtime.quality_baseline import describe_file


def source_plan(tmp_path):
    image = tmp_path / "source.jpg"
    Image.new("RGB", (32, 32)).save(image)
    return dict(
        test_opened=False,
        variants=[dict(name="balanced_upright", views=["source.jpg"], resolution=640)],
        sources={
            "source.jpg": dict(
                name="source.jpg", timestamp="1", source_image=describe_file(image)
            )
        },
    )


def test_prepared_detector_plan_rejects_changed_image_and_heldout_input(tmp_path):
    plan = source_plan(tmp_path)
    validate_inference_plan(plan)
    heldout = dict(plan, test_opened=True)
    with pytest.raises(ValueError, match="development"):
        validate_inference_plan(heldout)
    (tmp_path / "source.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_inference_plan(plan)


def test_prepared_detector_plan_cannot_overwrite_a_different_camera_mask(tmp_path):
    plan = source_plan(tmp_path)
    for name in ["cam0/frame.jpg", "cam1/frame.jpg"]:
        plan["sources"][name] = dict(plan["sources"]["source.jpg"], name=name)
    plan["variants"][0]["views"] = ["cam0/frame.jpg", "cam1/frame.jpg"]
    with pytest.raises(ValueError, match="basenames"):
        validate_inference_plan(plan)


def test_native_parity_rejects_a_runtime_ignoring_the_custom_predictor(tmp_path):
    plan = source_plan(tmp_path)

    class IgnoredPredictor:
        def predict(self, **options):
            # Simulates YOLOE.predict swallowing the explicit predictor option.
            import torch

            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(data=torch.zeros((0, 6))), masks=None
                )
            ]

    with pytest.raises(ValueError, match="custom predictor was not used"):
        predictor_parity(IgnoredPredictor(), plan)


def test_primary_progressive_plan_retains_registered_sources_and_rejects_changes(
    tmp_path, monkeypatch
):
    import copy
    import json
    import numpy as np
    import farm_runtime.quality.discovery as discovery

    image = tmp_path / "source.jpg"
    Image.new("RGB", (32, 32)).save(image)
    names = [f"camera_{i}.jpg" for i in range(4)]
    frames = []
    sources = {}
    for i, name in enumerate(names):
        pose = np.eye(4)
        pose[0, 3] = i
        frames.append(
            dict(
                source_image=name,
                frame_id=str(i),
                T_world_cam=pose.tolist(),
                K=np.eye(3).tolist(),
                depth_size=[32, 32],
            )
        )
        sources[name] = dict(
            name=name,
            timestamp=str(i),
            camera="cam0",
            shape_hw=[32, 32],
            camera_from_world_rotation=np.eye(3).tolist(),
            source_image=describe_file(image),
        )
    frame_path = tmp_path / "frames.json"
    frame_path.write_text(json.dumps(dict(frames=frames)))
    source = dict(
        test_opened=False,
        frames=describe_file(frame_path),
        sources=sources,
        variants=[dict(name="balanced_upright", views=names, resolution=640)],
    )
    source_path = tmp_path / "source_plan.json"
    source_path.write_text(json.dumps(source))
    model_root = tmp_path / "models"
    (model_root / "yoloe").mkdir(parents=True)
    checkpoint = model_root / "yoloe/model.pt"
    checkpoint.write_bytes(b"test weights")
    (model_root / "yoloe/mobileclip2_b.ts").write_bytes(b"test text encoder")
    vocabulary = tmp_path / "vocabulary.txt"
    vocabulary.write_text("person\ncabinet\n")

    def stop_before_inference(*a, **kw):
        raise RuntimeError("inference boundary")

    monkeypatch.setattr(discovery, "infer", stop_before_inference)
    args = SimpleNamespace(
        plan=source_path,
        views=2,
        confidence=0.25,
        world_up=[0, -1, 0],
        camera_policy="progressive",
        retained_plan=None,
        vocabulary=vocabulary,
        model_root=model_root,
        checkpoint=checkpoint,
        output=tmp_path / "first",
    )
    with pytest.raises(RuntimeError, match="inference boundary"):
        discovery.primary_profile(args)
    first = json.loads((args.output / "plan.json").read_text())
    args.retained_plan = args.output / "plan.json"
    args.output = tmp_path / "extended"
    args.views = 3
    with pytest.raises(RuntimeError, match="inference boundary"):
        discovery.primary_profile(args)
    extended = json.loads((args.output / "plan.json").read_text())
    assert extended["variants"][0]["views"][:2] == first["variants"][0]["views"]
    assert extended["registered_frames"] == source["frames"]

    # A matching filename cannot preserve observations from changed camera geometry.
    changed = copy.deepcopy(frames)
    changed[0]["T_world_cam"][0][3] += 1
    other_frames = tmp_path / "changed_frames.json"
    other_frames.write_text(json.dumps(dict(frames=changed)))
    source["frames"] = describe_file(other_frames)
    source_path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="pose changed"):
        discovery.primary_profile(args)

    changed = copy.deepcopy(frames)
    changed[0]["K"][0][0] *= 2
    other_frames.write_text(json.dumps(dict(frames=changed)))
    source["frames"] = describe_file(other_frames)
    source_path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="calibration changed"):
        discovery.primary_profile(args)

    source["frames"] = describe_file(frame_path)
    other_image = tmp_path / "changed.jpg"
    Image.new("RGB", (32, 32), color="red").save(other_image)
    source["sources"][names[0]]["source_image"] = describe_file(other_image)
    source_path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="pixels changed"):
        discovery.primary_profile(args)
