"""SEED-IV differential-entropy feature loader."""

import numpy as np

from .seed_feature import SEEDFeatureDataset


class SEEDIVFeatureDataset(SEEDFeatureDataset):
    TRIAL_LABELS = np.array(
        [
            [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
            [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
            [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
        ],
        dtype=np.int64,
    )

    def _load_trial_labels(self):
        return self.TRIAL_LABELS

    @staticmethod
    def _get_trial_label(trial_labels, session, trial_id):
        return int(trial_labels[session - 1, trial_id - 1])

