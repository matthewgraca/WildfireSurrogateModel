import torch

from wildfire.core.rng import ScalarRNG


def test_scalar_rng():
    rng1 = ScalarRNG()
    rng1.seed(42)
    value1 = rng1.rand()

    assert isinstance(value1, torch.Tensor)
    assert value1.dim() == 0
    assert value1.dtype == torch.float32
    assert 0.0 <= value1.item() < 1.0

    rng2 = ScalarRNG()
    rng2.seed(42)
    value2 = rng2.rand()
    assert torch.equal(value1, value2)

    rng3 = ScalarRNG()
    rng3.seed(84)
    value3 = rng3.rand()
    assert not torch.equal(value1, value3)
