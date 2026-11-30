from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from wildfire.surrogate.dataset import WildfireDataset, TransformedDataset
from wildfire.surrogate.transforms import MinMaxPerChannel

EXPECTED = Path(__file__).parents[1] / "fixtures" / "expected"

def test_dataset(dataloader):
    dataset = WildfireDataset(dataloader)

    assert len(dataset) == 2
    
    tensor = dataset[0]
    tensor_expected = torch.load(EXPECTED / "dataset_item_0.pt")
    assert (tensor == tensor_expected).all()

def test_min_max_norm(dataloader):
    dataset = WildfireDataset(dataloader)

    min_val = dataset.min_val
    min_val_expected = np.load(EXPECTED / "min.npy")
    assert (min_val == min_val_expected).all()

    max_val = dataset.max_val
    max_val_expected = np.load(EXPECTED / "max.npy")
    assert (max_val == max_val_expected).all()

def test_transformed_dataset(dataloader):
    dataset = WildfireDataset(dataloader)
    transform = MinMaxPerChannel(dataset.min_val, dataset.max_val)
    transformed_dataset = TransformedDataset(dataset, transform)

    tensor = transformed_dataset[1]
    tensor_expected = torch.load(EXPECTED / "normed_item_1.pt")
    assert (tensor == tensor_expected).all()

