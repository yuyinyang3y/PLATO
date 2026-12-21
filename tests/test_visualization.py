import numpy as np
import pytest

from examples.visualization import pca_rgb, preview


@pytest.mark.parametrize("views", [1, 2, 3])
def test_preview_layout_and_constant_maps(views):
    names = ["head", "left_wrist", "right_wrist"][:views]
    rgb = np.zeros((views, 32, 64, 3), dtype=np.float32)
    depth = np.ones_like(rgb[..., :1])
    features = np.ones((views, 2, 4, 8), dtype=np.float32)
    grid = preview(rgb, names, depth, rgb, features)
    assert grid.mode == "RGB"
    assert grid.height == 54 + views * (168 + 10)
    assert np.isfinite(pca_rgb(features)).all()


def test_feature_colors_shared_across_views():
    patches = np.random.default_rng(42).normal(size=(2, 4, 8))
    first, second = pca_rgb(np.stack([patches, patches]))
    np.testing.assert_allclose(first, second)
    assert first.max() > first.min()
