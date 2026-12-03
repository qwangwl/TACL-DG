"""Data loaders used by the standalone TACL-DG training loop."""

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


class SimpleDataset(TensorDataset):
    def get_data(self):
        return self.tensors


class TACLDGLoader:
    """Build one shuffled loader per source subject and one target loader."""

    def __init__(self, args, train_dataset, val_dataset):
        self.args = args
        self.train_dataset = {
            key: np.array(value, copy=True)
            for key, value in train_dataset.items()
        }
        self.val_dataset = {
            key: np.array(value, copy=True)
            for key, value in val_dataset.items()
        }
        self._normalize()

    def __call__(self):
        return self.create_train_loaders(), self.create_val_loader()

    def _normalize(self):
        train_data = self.train_dataset["data"]
        val_data = self.val_dataset["data"]
        train_shape = train_data.shape
        val_shape = val_data.shape
        flat_train = train_data.reshape(train_shape[0], -1)
        flat_val = val_data.reshape(val_shape[0], -1)

        subject_ids = self.train_dataset["groups"][:, 0]
        for subject_id in np.unique(subject_ids):
            subject_mask = subject_ids == subject_id
            scaler = MinMaxScaler(feature_range=(-1, 1))
            flat_train[subject_mask] = scaler.fit_transform(
                flat_train[subject_mask]
            )

        # This mirrors the original runner: the held-out subject is normalized
        # independently, without sharing statistics with source subjects.
        target_scaler = MinMaxScaler(feature_range=(-1, 1))
        flat_val[:] = target_scaler.fit_transform(flat_val)
        self.train_dataset["data"] = flat_train.reshape(train_shape)
        self.val_dataset["data"] = flat_val.reshape(val_shape)

    @staticmethod
    def _dataset(split):
        return SimpleDataset(
            torch.from_numpy(split["data"]).float(),
            torch.from_numpy(split["labels"]),
        )

    def _loader(self, split, shuffle):
        dataset = self._dataset(split)
        drop_last = bool(self.args.drop_last and len(dataset) >= self.args.batch_size)
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=shuffle,
            num_workers=self.args.num_workers,
            drop_last=drop_last,
        )

    def create_train_loaders(self):
        source_loaders = []
        subject_ids = self.train_dataset["groups"][:, 0]
        for subject_id in np.unique(subject_ids):
            mask = subject_ids == subject_id
            source_loaders.append(
                self._loader(
                    {
                        "data": self.train_dataset["data"][mask],
                        "labels": self.train_dataset["labels"][mask],
                    },
                    shuffle=True,
                )
            )

        data = self.train_dataset["data"]
        self.args.num_channels = int(data.shape[1])
        self.args.channel_feature_dim = int(np.prod(data.shape[2:]))
        self.args.num_classes = int(self.train_dataset["labels"].shape[-1])
        self.args.num_sources = len(source_loaders)
        return source_loaders

    def create_val_loader(self):
        return self._loader(self.val_dataset, shuffle=False)

