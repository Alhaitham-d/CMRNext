"""Check non-stride-aligned inputs through the real encoders and recurrent update."""

from argparse import Namespace

import pytest
import torch

from models.RAFT.raft import CMRNext


@pytest.mark.parametrize("with_uncertainty", [False, True])
def test_model_preserves_arbitrary_input_size_and_gradients(with_uncertainty):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = CMRNext(Namespace(small=False, dropout=0),
                        with_uncertainty=with_uncertainty, unc_type="NLL")
        # Four correlation levels need at least two cells at the coarsest level.
        rgb = torch.randn(1, 3, 132, 145)
        depth = torch.randn(1, 1, 132, 145)
        flows, uncertainties = model(rgb, depth, iters=1)
        assert flows[0].shape == (1, 2, 132, 145)
        loss = flows[0].square().mean()
        if with_uncertainty:
            assert uncertainties[0].shape == (1, 2, 132, 145)
            loss = loss + uncertainties[0].mean()
        else:
            assert uncertainties == [None]
        loss.backward()
        assert torch.isfinite(model.fnet_img.conv1.weight.grad).all()
    finally:
        torch.set_num_threads(threads)
