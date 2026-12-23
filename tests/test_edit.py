"""The weight edit on a small random vision transformer (CPU, no downloads)."""

import open_clip
import pytest
import torch
from open_clip import CLIP

from wefix.clip import CLIPModel
from wefix.exceptions import WeFixError
from wefix.removing import ComponentEditor

IMAGES = torch.randn(3, 3, 32, 32, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def native() -> CLIP:
    torch.manual_seed(0)
    vision = {"image_size": 32, "patch_size": 8, "width": 64, "layers": 6, "head_width": 16}
    text = {"context_length": 8, "vocab_size": 50, "width": 32, "heads": 2, "layers": 1}
    return CLIP(embed_dim=24, vision_cfg=vision, text_cfg=text).eval()


@pytest.fixture
def editor(native: CLIP) -> ComponentEditor:
    return ComponentEditor(CLIPModel.adapt_image_encoder(native), 4)


def _mask(editor: ComponentEditor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.rand(editor.components.values.shape, generator=generator) < 0.3


@torch.no_grad()
def test_conversion_keeps_the_embeddings(native: CLIP) -> None:
    expected = native.encode_image(IMAGES)
    encoder = CLIPModel.adapt_image_encoder(native)
    ComponentEditor(encoder, 4)
    assert torch.allclose(encoder(IMAGES), expected, atol=1e-5)


@torch.no_grad()
def test_components_rebuild_the_weights(editor: ComponentEditor) -> None:
    parts = editor.components
    for i, attention in enumerate(editor.attentions):
        rebuilt = torch.einsum("hci,hc,hcj->hij", parts.read[i], parts.values[i], parts.write[i])
        assert torch.allclose(rebuilt, attention.get_vo(), atol=1e-5)


@torch.no_grad()
def test_edit_sets_only_the_selected_coefficients(editor: ComponentEditor) -> None:
    """Outputs move onto the constants along removed components, and nowhere else."""
    mask, parts = _mask(editor), editor.components
    constants = torch.randn(mask.shape, generator=torch.Generator().manual_seed(2))
    heads, width = mask.shape[1], parts.read.shape[-1]
    values = torch.randn(5, heads, width, generator=torch.Generator().manual_seed(3))

    def coefficients(layer: int) -> torch.Tensor:
        attention = editor.attentions[layer]
        output = torch.einsum("nhi,hij->nhj", values, attention.get_vo())
        output = output + attention.vo_lin.bias.view(heads, -1)
        return torch.einsum("nhj,hcj->nhc", output, parts.write[layer])

    before = [coefficients(i) for i in range(len(mask))]
    editor.apply(mask, constants)
    for i, original in enumerate(before):
        expected = torch.where(mask[i], constants[i].expand_as(original), original)
        assert torch.allclose(coefficients(i), expected, atol=1e-4)
    editor.restore()
    for i, original in enumerate(before):
        assert torch.allclose(coefficients(i), original, atol=1e-5)


@torch.no_grad()
def test_exported_state_reproduces_the_edit(native: CLIP) -> None:
    encoder = CLIPModel.adapt_image_encoder(native)
    editor = ComponentEditor(encoder, 4)
    mask = _mask(editor)
    editor.apply(mask, torch.zeros(mask.shape))
    expected = encoder(IMAGES)
    state = editor.open_clip_state(native)
    fresh = open_clip.CLIP(
        embed_dim=24,
        vision_cfg={"image_size": 32, "patch_size": 8, "width": 64, "layers": 6, "head_width": 16},
        text_cfg={"context_length": 8, "vocab_size": 50, "width": 32, "heads": 2, "layers": 1},
    ).eval()
    fresh.load_state_dict(state)
    assert torch.allclose(fresh.encode_image(IMAGES), expected, atol=1e-4)


def test_wrong_mask_shape_is_refused(editor: ComponentEditor) -> None:
    with pytest.raises(WeFixError):
        editor.apply(torch.ones(1, 2, 3, dtype=torch.bool), torch.zeros(1, 2, 3))
