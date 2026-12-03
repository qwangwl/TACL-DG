"""DEAP loader and differential-entropy feature extraction."""

import pickle
from pathlib import Path

import numpy as np
from scipy import signal


class DEAPDataset:
    CHANNELS_LIST = [
        "FP1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
        "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
        "FP2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
        "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
    ]
    LABELS_LIST = ["valence", "arousal", "dominance", "liking"]
    SAMPLING_RATE = 128
    BASELINE_SECONDS = 3
    STIMULUS_SECONDS = 60

    def __init__(
        self,
        root_path,
        labels="valence",
        channels=None,
        subjects=None,
        window_sec=1.0,
        step_sec=None,
        feature_name="de",
        baseline_removal=True,
        use_lds=True,
    ):
        self.root_path = Path(root_path)
        self.subjects = subjects or list(range(1, 33))
        self.channel_indices = self._indices(
            channels,
            self.CHANNELS_LIST,
            "channels",
        )
        requested_labels = [labels] if isinstance(labels, str) else labels
        self.label_indices = self._indices(
            requested_labels,
            self.LABELS_LIST,
            "labels",
        )
        self.window_sec = window_sec
        self.step_sec = step_sec or window_sec
        self.feature_name = feature_name.lower()
        self.baseline_removal = baseline_removal
        self.use_lds = use_lds
        if self.feature_name not in {"de", "de_lds"}:
            raise ValueError("The standalone DEAP loader supports DE features")

    def __call__(self):
        data, labels, groups = [], [], []
        for subject in self.subjects:
            file_path = self.root_path / f"s{subject:02d}.dat"
            if not file_path.exists():
                continue
            with open(file_path, "rb") as file:
                pack = pickle.load(file, encoding="latin1")
            subject_data, subject_labels, subject_groups = self._process_subject(
                subject,
                pack["data"],
                pack["labels"],
            )
            data.append(subject_data)
            labels.append(subject_labels)
            groups.append(subject_groups)

        if not data:
            raise FileNotFoundError(
                f"No DEAP s01.dat ... s32.dat files found in {self.root_path}"
            )
        return {
            "data": np.concatenate(data),
            "labels": np.concatenate(labels),
            "groups": np.concatenate(groups),
        }

    def _process_subject(self, subject, samples, labels):
        samples = samples[:, self.channel_indices, :]
        labels = labels[:, self.label_indices]
        baseline = samples[
            ...,
            : self.BASELINE_SECONDS * self.SAMPLING_RATE,
        ]
        stimulus = samples[
            ...,
            self.BASELINE_SECONDS * self.SAMPLING_RATE :
            (self.BASELINE_SECONDS + self.STIMULUS_SECONDS)
            * self.SAMPLING_RATE,
        ]
        baseline_trials, baseline_windows, _ = self._segment(
            baseline,
            None,
        )
        stimulus_trials, stimulus_windows, stimulus_labels = self._segment(
            stimulus,
            labels,
        )
        baseline_features = self._differential_entropy(baseline_windows)
        stimulus_features = self._differential_entropy(stimulus_windows)

        if self.baseline_removal:
            for trial_id in np.unique(stimulus_trials):
                base_mean = baseline_features[
                    baseline_trials == trial_id
                ].mean(axis=0)
                stimulus_features[stimulus_trials == trial_id] -= base_mean

        if self.use_lds:
            for trial_id in np.unique(stimulus_trials):
                mask = stimulus_trials == trial_id
                stimulus_features[mask] = self._lds(
                    stimulus_features[mask]
                )

        groups = np.column_stack(
            [
                np.full(len(stimulus_trials), subject, dtype=np.int16),
                stimulus_trials.astype(np.int16),
            ]
        )
        return stimulus_features, stimulus_labels, groups

    def _segment(self, samples, labels):
        window_points = int(self.window_sec * self.SAMPLING_RATE)
        step_points = int(self.step_sec * self.SAMPLING_RATE)
        num_points = samples.shape[-1]
        starts = range(0, num_points - window_points + 1, step_points)
        windows = np.stack(
            [samples[..., start : start + window_points] for start in starts],
            axis=1,
        )
        num_trials, num_windows = windows.shape[:2]
        windows = windows.reshape(
            num_trials * num_windows,
            windows.shape[2],
            windows.shape[3],
        )
        trial_ids = np.repeat(
            np.arange(1, num_trials + 1),
            num_windows,
        )
        window_labels = (
            None
            if labels is None
            else np.repeat(labels, num_windows, axis=0)
        )
        return trial_ids, windows, window_labels

    def _differential_entropy(self, windows):
        bands = (1, 4, 8, 13, 31, 50)
        features = np.empty(
            (windows.shape[0], windows.shape[1], len(bands) - 1),
        )
        for band_index, (low, high) in enumerate(
            zip(bands[:-1], bands[1:])
        ):
            nyquist = 0.5 * self.SAMPLING_RATE
            b, a = signal.butter(
                3,
                [low / nyquist, high / nyquist],
                btype="band",
            )
            filtered = signal.filtfilt(b, a, windows, axis=-1)
            variance = np.var(filtered, ddof=1, axis=-1)
            features[..., band_index] = (
                0.5 * np.log(2 * np.pi * np.e * variance)
            )
        return features

    @staticmethod
    def _lds(data):
        num_time, num_channels, num_features = data.shape
        flattened = data.reshape(num_time, -1)
        prior = 0.01
        transition = 1.0
        noise = 0.0001
        observation = 1.0
        observation_noise = 1.0
        mean = flattened.mean(axis=0)
        transposed = flattened.T
        num_dims, num_samples = transposed.shape
        predicted_cov = np.zeros_like(transposed)
        state = np.zeros_like(transposed)
        gain = np.zeros_like(transposed)
        covariance = np.zeros_like(transposed)
        gain[:, 0] = prior / (prior + observation_noise)
        state[:, 0] = mean + gain[:, 0] * (
            transposed[:, 0] - prior
        )
        covariance[:, 0] = (1 - gain[:, 0]) * prior
        for index in range(1, num_samples):
            predicted_cov[:, index - 1] = (
                transition * covariance[:, index - 1] * transition + noise
            )
            gain[:, index] = predicted_cov[:, index - 1] / (
                predicted_cov[:, index - 1] + observation_noise
            )
            state[:, index] = (
                transition * state[:, index - 1]
                + gain[:, index]
                * (
                    transposed[:, index]
                    - observation * transition * state[:, index - 1]
                )
            )
            covariance[:, index] = (
                1 - gain[:, index] * observation
            ) * predicted_cov[:, index - 1]
        return state.T.reshape(num_time, num_channels, num_features)

    @staticmethod
    def _indices(requested, available, kind):
        if not requested:
            return np.arange(len(available))
        invalid = set(requested) - set(available)
        if invalid:
            raise ValueError(f"Unknown {kind}: {sorted(invalid)}")
        return np.where(np.isin(available, requested))[0]
