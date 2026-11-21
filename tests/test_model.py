import torch

from wildfire_simulator.datasets import WildfireDataset
from wildfire_simulator.forward_burn_process import ForwardBurnProcess
from wildfire_simulator.models import MK_UNet_Regression
from wildfire_simulator.trainers import pad_to_multiple_center

def test_model(dataloader):
    torch.manual_seed(42)

    dataset = WildfireDataset(dataloader)

    model = MK_UNet_Regression(
        in_channels=14,
        out_channels=2,
        channels=[16, 32, 64, 96, 160],
        final_activation='sigmoid'
    )

    burner = ForwardBurnProcess()
    input_tensor = burner(dataset[0], 30)
    input_tensor, _ = pad_to_multiple_center(input_tensor, 32)

    time = torch.tensor(30.0).view(1, 1, 1).expand(1, 512, 512)
    input_tensor = torch.cat([input_tensor, time])

    input_tensor = input_tensor.unsqueeze(0)

    output_tensor = model(input_tensor)
    assert output_tensor[0].shape == (1, 2, 512, 512)
    assert 0 <= output_tensor[0].min().item() < 0.5
    assert 0.5 <= output_tensor[0].max().item() < 1

