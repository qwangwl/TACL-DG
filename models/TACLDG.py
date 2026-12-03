"""TACL-DG model with an exact-budget straight-through channel gate."""

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, feature_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, feature_dim)

    def forward(self, inputs):
        inputs = inputs.reshape(inputs.size(0), -1)
        hidden_features = F.relu(self.fc1(inputs))
        return F.relu(self.fc2(hidden_features))


class LabelClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 3,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, features):
        return self.fc2(self.fc1(features))


class TACLDG(nn.Module):
    """Transferability-aware channel learning for domain generalization."""

    def __init__(
        self,
        num_channels: int,
        channel_feature_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        feature_dim: int = 64,
        classifier_hidden_dim: int = 64,
        num_selected_channels: int = 12,
    ):
        super().__init__()
        if not 1 <= num_selected_channels <= num_channels:
            raise ValueError(
                "num_selected_channels must be in [1, num_channels], "
                f"got {num_selected_channels} for {num_channels} channels"
            )

        self.num_channels = num_channels
        self.channel_feature_dim = channel_feature_dim
        self.num_classes = num_classes
        self.num_selected_channels = num_selected_channels

        self.feature_extractor = FeatureExtractor(
            input_dim=num_channels * channel_feature_dim,
            hidden_dim=hidden_dim,
            feature_dim=feature_dim,
        )
        self.classifier = LabelClassifier(
            input_dim=feature_dim,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
        )
        self.channel_logits = nn.Parameter(torch.zeros(num_channels))

    def get_selected_channel_indices(self):
        return torch.topk(
            self.channel_logits,
            k=self.num_selected_channels,
        ).indices.sort().values

    def get_channel_mask(self, mask_mode: str, hard_channel_mask=None):
        if mask_mode == "full":
            return self.channel_logits.new_ones(self.num_channels)

        soft_mask = torch.sigmoid(self.channel_logits)
        if hard_channel_mask is None:
            indices = torch.topk(
                self.channel_logits,
                k=self.num_selected_channels,
            ).indices
            hard_channel_mask = torch.zeros_like(self.channel_logits).scatter(
                0,
                indices,
                1.0,
            )
        else:
            hard_channel_mask = hard_channel_mask.to(
                device=self.channel_logits.device,
                dtype=self.channel_logits.dtype,
            )

        if mask_mode == "hard":
            return hard_channel_mask
        if mask_mode == "ste":
            return soft_mask + (hard_channel_mask - soft_mask).detach()
        raise ValueError(f"Unsupported mask mode: {mask_mode}")

    @torch.no_grad()
    def get_hard_channel_mask(self):
        """Create the exact-budget mask shared by one meta-iteration."""
        indices = self.get_selected_channel_indices()
        return torch.zeros_like(self.channel_logits).scatter(0, indices, 1.0)

    def forward(self, inputs, mask_mode: str = "full", hard_channel_mask=None):
        inputs = inputs.reshape(inputs.size(0), self.num_channels, -1)
        channel_mask = self.get_channel_mask(mask_mode, hard_channel_mask)
        masked_inputs = inputs * channel_mask.view(1, -1, 1)
        features = self.feature_extractor(masked_inputs.flatten(1))
        return self.classifier(features)

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor, **kwargs) -> torch.Tensor:
        self.eval()
        return torch.argmax(self(inputs, mask_mode="hard"), dim=1)

    def forward_sparse(self, sparse_inputs, channel_indices):
        """Run inference after physically pruning unselected input columns."""
        batch_size, _, channel_dim = sparse_inputs.shape
        sparse_inputs = sparse_inputs.reshape(batch_size, -1)
        dim_indices = torch.arange(channel_dim, device=sparse_inputs.device)
        feature_indices = (
            channel_indices.unsqueeze(1) * channel_dim + dim_indices
        ).reshape(-1)
        selected_weight = self.feature_extractor.fc1.weight.index_select(
            1,
            feature_indices,
        )
        hidden = F.relu(
            F.linear(
                sparse_inputs,
                selected_weight,
                self.feature_extractor.fc1.bias,
            )
        )
        hidden = F.relu(self.feature_extractor.fc2(hidden))
        return self.classifier(hidden)

    @torch.no_grad()
    def predict_sparse(self, inputs: torch.Tensor) -> torch.Tensor:
        self.eval()
        indices = self.get_selected_channel_indices()
        inputs = inputs.reshape(inputs.size(0), self.num_channels, -1)
        sparse_inputs = inputs[:, indices, :]
        logits = self.forward_sparse(sparse_inputs, indices.to(inputs.device))
        return torch.argmax(logits, dim=1)

    def get_parameters(self) -> List[Dict[str, Any]]:
        return [{"params": self.parameters(), "lr_mult": 1}]

    def get_state(self) -> Dict[str, Any]:
        return {"model": self.state_dict()}

    def load_state(self, state: Dict[str, Any]) -> None:
        self.load_state_dict(state["model"] if "model" in state else state)

