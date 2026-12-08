"""Serializable equivalents of GSFixer's deterministic preloaded data iterators.

The native Dataset reads all RGBs before iteration, so worker execution does not
change a sample. We retain its RandomSampler RNG draws and persistent-worker
iterator-reset behavior, while making the unconsumed camera order explicit.
"""

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {"path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size}


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("Visible CUDA device count changed across continuation")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def tree_to(value, device):
    """Move checkpoint tensors, preserving Parameter type and requires_grad."""
    if isinstance(value, torch.nn.Parameter):
        return torch.nn.Parameter(value.detach().to(device), requires_grad=value.requires_grad)
    if torch.is_tensor(value):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: tree_to(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        items = [tree_to(item, device) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [tree_to(item, device) for item in value]
    return value


def capture_gaussians(gaussians):
    """Supplement native capture() with exposure state omitted by upstream."""
    return {"native": tree_to(gaussians.capture(), "cpu"),
            "exposure": tree_to(gaussians._exposure, "cpu"),
            "exposure_optimizer": tree_to(gaussians.exposure_optimizer.state_dict(), "cpu"),
            "exposure_mapping": gaussians.exposure_mapping,
            "pretrained_exposures": tree_to(gaussians.pretrained_exposures, "cpu"),
            "extra": {name: tree_to(getattr(gaussians, name), "cpu") for name in
                      ("tmp_radii", "max_sh_degree", "optimizer_type", "percent_dense")
                      if hasattr(gaussians, name)}}


def restore_gaussians(gaussians, saved, training_args, device):
    # Set exposure before native restore builds its optimizer parameter groups.
    gaussians._exposure = tree_to(saved["exposure"], device)
    gaussians.exposure_mapping = saved["exposure_mapping"]
    gaussians.pretrained_exposures = tree_to(saved["pretrained_exposures"], device)
    # Let Optimizer.load_state_dict apply its own per-state device policy. Adam
    # step counters normally stay on CPU when capturable=False; eagerly moving
    # the whole optimizer dictionary to CUDA would change that native behavior.
    native_values = tuple(value if isinstance(value, dict) and "state" in value and "param_groups" in value
                          else tree_to(value, device) for value in saved["native"])
    gaussians.restore(native_values, training_args)
    gaussians.exposure_optimizer.load_state_dict(saved["exposure_optimizer"])
    for name, value in saved["extra"].items():
        setattr(gaussians, name, tree_to(value, device))


class _LoaderIterator:
    def __init__(self, loader):
        self.loader = loader
        self.epoch = -1
        self.reset(draw_base=True)

    def reset(self, draw_base):
        # DataLoader draws _base_seed even for sequential/zero-worker loaders.
        if draw_base:
            self.base_seed = torch.empty((), dtype=torch.int64).random_().item()
        self.epoch += 1
        self.cursor = 0
        self.order = None
        # Multiprocessing DataLoader prefetches at iterator construction. In the
        # zero-worker case RandomSampler starts only at the first next() call.
        if self.loader.num_workers > 0:
            self._prepare_order()
        return self

    def _prepare_order(self):
        if self.order is not None:
            return
        count = len(self.loader.dataset)
        if self.loader.shuffle:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
            self.order = torch.randperm(count, generator=generator).tolist()
        else:
            self.order = list(range(count))

    def __iter__(self):
        return self

    def __next__(self):
        self._prepare_order()
        if self.cursor >= len(self.order):
            raise StopIteration
        stop = min(self.cursor + self.loader.batch_size, len(self.order))
        indices = self.order[self.cursor:stop]
        if self.loader.drop_last and len(indices) < self.loader.batch_size:
            self.cursor = len(self.order)
            raise StopIteration
        self.cursor = stop
        return default_collate([self.loader.dataset[index] for index in indices])

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor, "order": self.order,
                "base_seed": self.base_seed}

    def load_state_dict(self, state):
        self.epoch, self.cursor = state["epoch"], state["cursor"]
        self.order, self.base_seed = state["order"], state["base_seed"]
        if self.order is not None:
            assert sorted(self.order) == list(range(len(self.loader.dataset)))
            assert 0 <= self.cursor <= len(self.order)


class ReplayDataLoader:
    """Narrow native-compatible loader: map dataset, no transforms/custom sampler.

    Pinning and worker IPC are execution details and are omitted. The sampler's
    CPU RNG consumption, order, collation and persistent iterator identity remain
    explicit and are independently compared with real torch DataLoader in tests.
    """

    def __init__(self, dataset, batch_size=1, shuffle=False, num_workers=0,
                 persistent_workers=False, pin_memory=False, drop_last=False, **kwargs):
        if kwargs:
            raise ValueError(f"Unsupported native DataLoader options: {sorted(kwargs)}")
        if shuffle and len(dataset) == 0:
            raise ValueError("RandomSampler cannot sample an empty dataset")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Only ordinary positive batch sizes are supported")
        if persistent_workers and num_workers < 1:
            raise ValueError("persistent_workers requires positive num_workers")
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle
        self.num_workers, self.persistent_workers = num_workers, persistent_workers
        self.pin_memory, self.drop_last = pin_memory, drop_last
        self._iterator = None
        self._last_iterator = None

    def __len__(self):
        count = len(self.dataset)
        return count // self.batch_size if self.drop_last else (count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.persistent_workers:
            if self._iterator is None:
                self._iterator = _LoaderIterator(self)
            else:
                self._iterator.reset(draw_base=False)
            result = self._iterator
        else:
            result = _LoaderIterator(self)
        self._last_iterator = result
        return result

    def state_dict(self):
        return {"size": len(self.dataset), "batch_size": self.batch_size,
                "shuffle": self.shuffle, "num_workers": self.num_workers,
                "persistent_workers": self.persistent_workers,
                "iterator": self._last_iterator.state_dict() if self._last_iterator else None}

    def load_state_dict(self, state):
        for key in ("batch_size", "shuffle", "num_workers", "persistent_workers"):
            assert getattr(self, key) == state[key], f"Loader configuration changed: {key}"
        assert len(self.dataset) == state["size"], "Dataset size changed"
        if state["iterator"] is not None:
            # Allocate without drawing RNG: the checkpoint owns the exact state.
            result = object.__new__(_LoaderIterator)
            result.loader = self
            result.load_state_dict(state["iterator"])
            self._last_iterator = result
            if self.persistent_workers:
                self._iterator = result
        return self._last_iterator


class StatefulRegSet:
    """Exact native RegSet shuffle rules with a serializable permutation cursor."""

    def __init__(self):
        self.clear()

    def __len__(self):
        return len(self.data)

    def clear(self):
        self.data, self.order, self.cursor = [], None, 0

    def populate(self, reg_data):
        self.data.extend(reg_data)
        self.order = torch.randperm(len(self.data)).tolist()
        self.cursor = 0

    def __next__(self):
        if not self.data:
            raise StopIteration
        if self.order is None or self.cursor >= len(self.order):
            self.order = torch.randperm(len(self.data)).tolist()
            self.cursor = 0
        index = self.order[self.cursor]
        self.cursor += 1
        return self.data[index]

    def state_dict(self, include_data=True):
        result = {"size": len(self.data), "order": self.order, "cursor": self.cursor}
        if include_data:
            result["data"] = self.data
        return result

    def load_state_dict(self, state):
        if "data" in state:
            self.data = state["data"]
        assert len(self.data) == state["size"], "Generated clip contents changed"
        self.order, self.cursor = state["order"], state["cursor"]
        if self.order is not None:
            assert sorted(self.order) == list(range(len(self.data)))
            assert 0 <= self.cursor <= len(self.order)
