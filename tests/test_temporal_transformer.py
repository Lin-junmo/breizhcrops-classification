"""轻量时序 Transformer 的形状、有限值和 mask 基础测试。"""

import torch

from src.models.temporal_transformer import TemporalTransformer


def test_forward_shape_and_finite():
    model = TemporalTransformer().eval()
    x = torch.randn(3, 45, 10)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (3, 9)
    assert torch.isfinite(logits).all()


def test_masked_forward_and_position_encoding():
    model = TemporalTransformer(d_model=32, n_heads=4, n_layers=1, d_ff=64).eval()
    x = torch.randn(2, 45, 10)
    mask = torch.ones(2, 45)
    mask[:, 30:] = 0
    with torch.no_grad():
        logits = model(x, mask)
    assert logits.shape == (2, 9)
    assert torch.isfinite(logits).all()
    assert model.position.pe.shape[1] == 45


def test_padding_mask_ignores_masked_steps():
    # PyTorch 的 src_key_padding_mask：True 表示忽略该位置。
    model = TemporalTransformer(d_model=32, n_heads=4, n_layers=1, d_ff=64).eval()
    x = torch.randn(2, 24, 10)
    mask = torch.ones(2, 24)
    mask[:, 18:] = 0
    x2 = x.clone()
    x2[:, 18:] = 999.0
    with torch.no_grad():
        a = model(x, mask)
        b = model(x2, mask)
    assert torch.allclose(a, b, atol=1e-6), "masked positions changed the prediction"
