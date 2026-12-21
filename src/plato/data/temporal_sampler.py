"""Global frame shuffling and optional block shuffling for video datasets."""

import math

import numpy as np
import torch
from torch.utils.data import BatchSampler, Sampler


class GlobalSampler(Sampler):
    """Match the Wall-X full-pool sampler for one ordered set of windows."""

    def __init__(self, size, rank, world, seed):
        self.size, self.rank, self.world, self.seed = size, rank, world, seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.size / self.world)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        order = np.arange(self.size, dtype=np.int64)
        rng.shuffle(order)
        pad = len(self) * self.world - self.size
        if pad:
            order = np.concatenate((order, np.resize(order, pad)))
        local = order[self.rank :: self.world].copy()
        del order
        rng.shuffle(local)
        return map(int, local)


class TaggedDataset:
    """Return the requested batch number even when workers finish out of order."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, key):
        batch, index = key
        return batch, self.dataset[index]


class TrainingBatches(BatchSampler):
    """Record delivered batches only. DataLoader may have prefetched many more."""

    def __init__(self, sampler, batch_size, drop_last):
        super().__init__(sampler, batch_size, drop_last)
        self.epoch = self.next_batch = 0
        self.delivered = set()

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        for batch, indices in enumerate(super().__iter__()):
            if batch >= self.next_batch and batch not in self.delivered:
                yield [(batch, i) for i in indices]

    def advance(self, batch):
        self.delivered.add(batch)
        while self.next_batch in self.delivered:
            self.delivered.remove(self.next_batch)
            self.next_batch += 1

    def finish_epoch(self):
        self.epoch += 1
        self.next_batch = 0
        self.delivered.clear()

    def state_dict(self):
        s = self.sampler
        return {
            "epoch": self.epoch,
            "next_batch": self.next_batch,
            "delivered": sorted(self.delivered),
            "layout": (
                s.size,
                s.world,
                s.rank,
                s.seed,
                getattr(s, "block_size", 0),
                self.batch_size,
                self.drop_last,
            ),
        }

    def load_state_dict(self, state):
        if state["layout"] != self.state_dict()["layout"]:
            raise ValueError(
                "Resume requires the same windows, ranks, shuffle and batch size"
            )
        self.epoch = state["epoch"]
        self.next_batch = state["next_batch"]
        self.delivered = set(state["delivered"])
        if self.next_batch == len(self):
            self.finish_epoch()


class BlockSampler(Sampler):
    def __init__(self, size, block_size, rank, world, seed):
        self.size = size
        self.block_size = block_size
        self.rank = rank
        self.world = world
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.size / self.world)

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(
            math.ceil(self.size / self.block_size), generator=rng
        ).tolist()
        # Use disjoint slices of the same permutation. Pad only at the very end.
        begin = self.rank * len(self)
        end = begin + len(self)
        offset = 0
        while offset < end:
            for block in order:
                start = block * self.block_size
                length = min(self.block_size, self.size - start)
                if offset + length > begin and offset < end:
                    local = torch.Generator().manual_seed(
                        self.seed + self.epoch * len(order) + block
                    )
                    perm = torch.randperm(length, generator=local).tolist()
                    for j in perm[max(0, begin - offset) : end - offset]:
                        yield start + j
                offset += length
                if offset >= end:
                    return
