"""Scalar RNG: the single-scalar torch generator the burn processes sample from."""
import torch


class ScalarRNG:
    def __init__(self):
        self.generator = torch.Generator()

    def seed(self, seed_value):
        self.generator.manual_seed(seed_value)

    def rand(self):
        return torch.rand((), generator=self.generator)
