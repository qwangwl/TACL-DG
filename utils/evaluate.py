"""Evaluation metrics."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    features, labels = data_loader.dataset.get_data()[:2]
    labels = labels.argmax(dim=1) if labels.dim() > 1 else labels
    predictions = model.predict(features.float().to(device)).cpu().numpy()
    labels = labels.cpu().numpy()
    return (
        accuracy_score(labels, predictions) * 100.0,
        f1_score(labels, predictions, average="macro"),
    )
