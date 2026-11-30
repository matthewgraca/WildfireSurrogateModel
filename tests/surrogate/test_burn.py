from pathlib import Path
import torch

from wildfire.surrogate.dataset import WildfireDataset
from wildfire.surrogate.burn import ForwardBurnProcess

EXPECTED = Path(__file__).parents[1] / "fixtures" / "expected"

def test_forward_burn_process(dataloader):
    dataset = WildfireDataset(dataloader)
    burner = ForwardBurnProcess()

    tensor = dataset[0]

    new_tensor = burner(tensor, 30)
    tensor_expected = torch.load(EXPECTED / "burned_item_0.pt")
    assert (new_tensor == tensor_expected).all()

