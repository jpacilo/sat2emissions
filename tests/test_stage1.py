"""Stage-1 model and loss (skipped unless the ``ml`` extra is installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from sat2emissions.stage1.model import MultitaskNet, multitask_loss  # noqa: E402


@pytest.mark.parametrize("bands", [("B04", "B03", "B02", "B08", "B11", "B12"), ("B04", "B03", "B02")])
def test_model_takes_the_crop_and_returns_two_outputs_in_range(bands):
    net = MultitaskNet(bands, pretrained=False).eval()
    assert net.backbone.conv1.in_channels == len(bands)
    with torch.no_grad():
        logit, cf = net(torch.rand(2, len(bands), 52, 52))
    assert logit.shape == cf.shape == (2,)
    assert ((cf >= 0) & (cf <= 1)).all()


def test_regression_term_ignores_rows_without_a_label():
    logit, y_on = torch.zeros(4), torch.ones(4)
    y_cf = torch.tensor([0.5, 0.5, -1.0, -1.0])  # rows 2 and 3 have no capacity-factor label
    a = multitask_loss(logit, torch.tensor([0.4, 0.6, 0.0, 0.0]), y_on, y_cf, 1.0, 0.2, 0.8, 0.1)
    b = multitask_loss(logit, torch.tensor([0.4, 0.6, 1.0, 1.0]), y_on, y_cf, 1.0, 0.2, 0.8, 0.1)
    assert torch.allclose(a[0], b[0])
    assert np.isclose(a[2].item(), 0.5 * 0.1**2)  # Huber, quadratic part, both errors 0.1


def test_no_labels_in_batch_gives_a_finite_loss():
    out = multitask_loss(torch.zeros(3), torch.rand(3), torch.ones(3), -torch.ones(3), 1.0, 0.2, 0.8, 0.1)
    assert torch.isfinite(out[0])
