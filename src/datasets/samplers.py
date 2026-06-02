"""
HuBMAP 2026: Multi-Source Batch Sampler.
Enforces the 3:5 (Dataset 1 : Dataset 2) ratio in every training batch.
"""

import math
import random
from typing import Iterator, List

from torch.utils.data import Sampler


class RatioBatchSampler(Sampler):
    """
    Yields batches ensuring a strict ratio of samples from two different datasets.
    Replicates the 1st-place 'GroupMultiSourceSampler'.
    """

    def __init__(self, d1_indices: List[int], d2_indices: List[int], d1_per_batch: int = 3, d2_per_batch: int = 5):
        self.d1_indices = d1_indices
        self.d2_indices = d2_indices
        self.d1_per_batch = d1_per_batch
        self.d2_per_batch = d2_per_batch
        self.batch_size = d1_per_batch + d2_per_batch
        
        # Calculate how many batches constitute one "epoch"
        # We define an epoch by the exhaustion of the larger dataset (Dataset 2)
        self.num_batches = math.ceil(len(self.d2_indices) / self.d2_per_batch)

    def __iter__(self) -> Iterator[List[int]]:
        # Shuffle indices at the start of each epoch
        random.shuffle(self.d1_indices)
        random.shuffle(self.d2_indices)
        
        d1_ptr = 0
        d2_ptr = 0
        
        for _ in range(self.num_batches):
            batch = []
            
            # Fetch D1 samples (wrap around if exhausted)
            for _ in range(self.d1_per_batch):
                batch.append(self.d1_indices[d1_ptr])
                d1_ptr = (d1_ptr + 1) % len(self.d1_indices)
                
            # Fetch D2 samples (wrap around if exhausted)
            for _ in range(self.d2_per_batch):
                batch.append(self.d2_indices[d2_ptr])
                d2_ptr = (d2_ptr + 1) % len(self.d2_indices)
                
            # Shuffle within the batch so D1 and D2 are mixed
            random.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.num_batches