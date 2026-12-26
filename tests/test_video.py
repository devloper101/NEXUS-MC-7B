import numpy as np
import pytest
import torch
from nexus_mc.model import ModelConfig, NEXUSMC
from nexus_mc.multimodal import (VideoConfig, FrameEncoder, VisualAdapter,
                                 MultimodalNEXUSMC, load_base_or_multimodal)
from nexus_mc.video_data import extract_frames, sample_video, sample_cached, sample_image


def tiny():
    return ModelConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                       num_hidden_layers=2, num_attention_heads=2,
                       max_position_embeddings=64)


def video_cfg():
    return VideoConfig(image_size=24, max_frames=3, visual_width=8, tokens_per_side=2)


def test_extract_and_sample(video, tmp_path):
    frames = extract_frames(video, tmp_path / "cache", 0.5)
    assert len(frames) == 4
    assert [f["time"] for f in frames] == sorted(f["time"] for f in frames)
    sampled = sample_video(video, 3, 24)
    assert sampled.shape == (3, 3, 24, 24)
    assert sampled[0].mean() < sampled[-1].mean()
    cached = sample_cached({"frames": frames}, tmp_path / "cache", 3, 24)
    assert cached.shape == sampled.shape
    assert cached[0].mean() < cached[-1].mean()


def test_corrupt_video(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        sample_video(path, 2, 16)


def test_screenshot(tmp_path):
    import cv2
    path = tmp_path / "scene.png"
    assert cv2.imwrite(str(path), np.full((12, 16, 3), 128, dtype=np.uint8))
    frames = sample_image(path, 3, 24)
    assert frames.shape == (3, 3, 24, 24)
    np.testing.assert_array_equal(frames[0], frames[2])


def test_encoder_projector():
    frames = torch.rand(2, 3, 3, 24, 24)
    assert FrameEncoder(video_cfg())(frames).shape == (2, 3, 4, 8)
    assert VisualAdapter(video_cfg(), 16)(frames).shape == (2, 12, 16)


def test_multimodal_backward_and_checkpointing():
    model = MultimodalNEXUSMC(tiny(), video_cfg())
    model.gradient_checkpointing = True
    ids = torch.randint(0, 32, (2, 5))
    frames = torch.rand(2, 3, 3, 24, 24)
    out = model(ids, labels=ids, frames=frames)
    assert out["logits"].shape == (2, 17, 32)
    out["loss"].backward()
    assert model.visual.projector[1].weight.grad is not None
    assert model.layers[0].attn.qkv.weight.grad is not None


def test_text_checkpoint_compatibility():
    base = NEXUSMC(tiny()).eval()
    model = MultimodalNEXUSMC(tiny(), video_cfg()).eval()
    load_base_or_multimodal(model, base.state_dict())
    ids = torch.randint(0, 32, (2, 5))
    torch.testing.assert_close(base(ids)["logits"], model(ids)["logits"])
    torch.testing.assert_close(base(ids, labels=ids)["loss"], model(ids, labels=ids)["loss"])
    assert torch.equal(base.generate(ids, 2, 0), model.generate(ids, 2, 0))
    broken = dict(base.state_dict())
    del broken["norm.weight"]
    with pytest.raises(ValueError):
        load_base_or_multimodal(model, broken)


def test_video_smoke(video):
    model = MultimodalNEXUSMC(tiny(), video_cfg()).eval()
    frames = torch.from_numpy(sample_video(video, 2, 24))[None]
    ids = torch.tensor([[1, 2, 3]])
    result = model.generate_video(ids, frames, max_new_tokens=2, temperature=0)
    assert result.shape == (1, 5)
