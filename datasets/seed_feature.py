"""SEED differential-entropy feature loader."""

import re
from pathlib import Path

import numpy as np
import scipy.io as scio


class SEEDFeatureDataset:
    CHANNELS_LIST = [
        "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
        "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
        "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
        "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4",
        "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6",
        "P8", "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1",
        "O1", "OZ", "O2", "CB2",
    ]

    def __init__(
        self,
        root_path,
        feature_name="de_LDS",
        channels=None,
        subjects=None,
        sessions=1,
    ):
        self.root_path = Path(root_path)
        self.feature_name = feature_name
        self.channel_indices = self._get_channel_indices(channels)
        self.subjects = subjects or list(range(1, 16))
        self.sessions = [sessions] if isinstance(sessions, int) else sessions
        if self.sessions is None:
            self.sessions = [1, 2, 3]

    def __call__(self):
        data, labels, groups = [], [], []
        trial_labels = self._load_trial_labels()
        for info in self._get_meta_info():
            mat_data = scio.loadmat(
                info["file_path"],
                verify_compressed_data_integrity=False,
            )
            trial_ids = sorted(
                int(re.findall(fr"{self.feature_name}(\d+)", key)[0])
                for key in mat_data
                if key.startswith(self.feature_name)
            )
            for trial_id in trial_ids:
                trial_data = mat_data[
                    f"{self.feature_name}{trial_id}"
                ].transpose(1, 0, 2)
                trial_data = trial_data[:, self.channel_indices, :]
                num_samples = len(trial_data)
                label = self._get_trial_label(
                    trial_labels,
                    info["session"],
                    trial_id,
                )
                data.append(trial_data)
                labels.append(
                    np.full(num_samples, label, dtype=np.int64)
                )
                groups.append(
                    np.column_stack(
                        [
                            np.full(num_samples, info["subject"], dtype=np.int16),
                            np.full(num_samples, trial_id, dtype=np.int16),
                            np.full(num_samples, info["session"], dtype=np.int16),
                        ]
                    )
                )

        if not data:
            raise FileNotFoundError(
                f"No SEED feature files found below {self.root_path}"
            )
        return {
            "data": np.concatenate(data),
            "labels": np.concatenate(labels),
            "groups": np.concatenate(groups),
        }

    def _get_meta_info(self):
        meta_info = []
        for session in self.sessions:
            session_path = self.root_path / str(session)
            for file_path in sorted(session_path.glob("*.mat")):
                subject = int(file_path.stem.split("_")[0])
                if subject in self.subjects:
                    meta_info.append(
                        {
                            "session": session,
                            "subject": subject,
                            "file_path": file_path,
                        }
                    )
        return meta_info

    def _load_trial_labels(self):
        label_path = self.root_path / "label.mat"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing SEED label file: {label_path}")
        return scio.loadmat(
            label_path,
            verify_compressed_data_integrity=False,
        )["label"][0]

    @staticmethod
    def _get_trial_label(trial_labels, session, trial_id):
        del session
        return int(trial_labels[trial_id - 1] + 1)

    def _get_channel_indices(self, channels):
        if not channels:
            return np.arange(len(self.CHANNELS_LIST))
        invalid = set(channels) - set(self.CHANNELS_LIST)
        if invalid:
            raise ValueError(f"Unknown channels: {sorted(invalid)}")
        return np.where(np.isin(self.CHANNELS_LIST, channels))[0]

