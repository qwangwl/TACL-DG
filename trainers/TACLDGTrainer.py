"""Source-to-source meta-transfer training for TACL-DG."""

import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call


def solve_mgda_weights(
    gradients: torch.Tensor,
    max_iter: int = 50,
    tolerance: float = 1e-6,
) -> torch.Tensor:
    """Find the minimum-norm convex combination with Frank-Wolfe."""
    gradients = gradients.detach()
    num_objectives = gradients.size(0)
    gram = gradients @ gradients.T
    weights = torch.full(
        (num_objectives,),
        1.0 / num_objectives,
        device=gradients.device,
        dtype=gradients.dtype,
    )

    for _ in range(max_iter):
        gram_weights = gram.mv(weights)
        vertex_index = torch.argmin(gram_weights)
        gap = weights.dot(gram_weights) - gram_weights[vertex_index]
        if gap <= tolerance:
            break

        vertex = torch.zeros_like(weights)
        vertex[vertex_index] = 1.0
        direction = vertex - weights
        denominator = direction.dot(gram.mv(direction))
        if denominator <= 1e-12:
            break

        step_size = (gap / denominator).clamp(0.0, 1.0)
        new_weights = weights + step_size * direction
        if torch.max(torch.abs(new_weights - weights)) <= tolerance:
            weights = new_weights
            break
        weights = new_weights

    return weights


class TACLDGTrainer:
    """Exact-budget meta-transfer trainer with MGDA aggregation."""

    def __init__(
        self,
        model,
        optimizer,
        lr_scheduler=None,
        max_iter: int = 1000,
        log_interval: int = 50,
        early_stop: int = 0,
        device="cuda:0",
        inner_learning_rate: float = 1e-3,
        num_inner_steps: int = 1,
        num_domains_per_iter: int = 3,
        second_order: bool = True,
        **kwargs,
    ):
        if num_inner_steps < 0:
            raise ValueError("num_inner_steps must be >= 0")
        if num_domains_per_iter < 2:
            raise ValueError("num_domains_per_iter must be >= 2")

        self.model = model.to(device)
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.max_iter = max_iter
        self.log_interval = log_interval
        self.early_stop = early_stop
        self.device = device

        self.inner_learning_rate = inner_learning_rate
        self.num_inner_steps = num_inner_steps
        self.num_domains_per_iter = num_domains_per_iter
        self.second_order = second_order
        self.coordination_name = "w"

        self.stop = 0
        self.best_model_state = None
        self.channel_history = []
        self.channel_selection_counts = torch.zeros(
            self.model.num_channels,
            dtype=torch.long,
        )
        self.previous_selection = None
        self.adapt_names = [
            name
            for name, _ in self.model.named_parameters()
            if name.startswith(("feature_extractor.", "classifier."))
        ]

    def get_model_state(self):
        if hasattr(self.model, "get_state"):
            return self.model.get_state()
        return self.model.state_dict()

    def get_best_model_state(self):
        return self.best_model_state

    def _query_ids_for_support(self, support_id, domain_ids):
        return [
            query_id
            for query_id in domain_ids
            if query_id != support_id
        ]

    def _collect_coordination_gradients(self, transfer_losses):
        shared_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        objective_gradients = []
        for transfer_loss in transfer_losses:
            gradients = torch.autograd.grad(
                transfer_loss,
                shared_parameters,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            flat_gradient = torch.cat(
                [
                    (
                        torch.zeros_like(parameter)
                        if gradient is None
                        else gradient
                    ).detach().reshape(-1)
                    for parameter, gradient in zip(
                        shared_parameters,
                        gradients,
                    )
                ]
            )
            objective_gradients.append(flat_gradient)
        return torch.stack(objective_gradients, dim=0)

    def _coordinate_gradients(self, gradients):
        return solve_mgda_weights(gradients)

    def _coordination_weights(self, transfer_losses):
        gradients = self._collect_coordination_gradients(transfer_losses)
        return self._coordinate_gradients(gradients)

    def _combine_losses(self, support_loss, meta_loss):
        return support_loss + meta_loss

    def train(self, source_loaders, target_loader):
        num_sources = len(source_loaders)
        num_sampled = min(self.num_domains_per_iter, num_sources)
        if num_sampled < 2:
            raise ValueError("TACL-DG needs at least two source domains")

        best_accuracy = 0.0
        history = []
        source_iterators = [iter(loader) for loader in source_loaders]

        for iteration in range(self.max_iter):
            self.model.train()
            domain_ids = random.sample(range(num_sources), num_sampled)
            batches = {}
            for domain_id in domain_ids:
                support_x, support_y = self._get_next_batch(
                    source_iterators,
                    source_loaders,
                    domain_id,
                )
                query_x, query_y = self._get_next_batch(
                    source_iterators,
                    source_loaders,
                    domain_id,
                )
                batches[domain_id] = {
                    "support_x": support_x,
                    "support_y": self._class_labels(support_y),
                    "query_x": query_x,
                    "query_y": self._class_labels(query_y),
                }

            hard_mask = self.model.get_hard_channel_mask()
            sparse_kwargs = {
                "mask_mode": "ste",
                "hard_channel_mask": hard_mask,
            }
            global_params = dict(self.model.named_parameters())
            transfer_losses = []
            complete_losses = []
            support_losses = []

            for support_id in domain_ids:
                support_x = batches[support_id]["support_x"]
                support_y = batches[support_id]["support_y"]
                fast_params = dict(global_params)

                for _ in range(self.num_inner_steps):
                    logits = functional_call(
                        self.model,
                        fast_params,
                        (support_x,),
                        sparse_kwargs,
                    )
                    inner_loss = F.cross_entropy(logits, support_y)
                    gradients = torch.autograd.grad(
                        inner_loss,
                        [fast_params[name] for name in self.adapt_names],
                        create_graph=self.second_order,
                        allow_unused=True,
                    )
                    for name, gradient in zip(self.adapt_names, gradients):
                        if gradient is not None:
                            fast_params[name] = (
                                fast_params[name]
                                - self.inner_learning_rate * gradient
                            )

                query_losses = []
                for query_id in self._query_ids_for_support(
                    support_id,
                    domain_ids,
                ):
                    query_logits = functional_call(
                        self.model,
                        fast_params,
                        (batches[query_id]["query_x"],),
                        sparse_kwargs,
                    )
                    query_losses.append(
                        F.cross_entropy(
                            query_logits,
                            batches[query_id]["query_y"],
                        )
                    )

                transfer_loss = torch.stack(query_losses).mean()
                transfer_losses.append(transfer_loss)
                complete_losses.append(transfer_loss)

                full_logits = functional_call(
                    self.model,
                    global_params,
                    (support_x,),
                    {"mask_mode": "full"},
                )
                support_losses.append(
                    F.cross_entropy(full_logits, support_y)
                )

            mixed_weights = self._coordination_weights(transfer_losses)

            meta_loss = sum(
                weight * loss
                for weight, loss in zip(mixed_weights, complete_losses)
            )
            support_loss = torch.stack(support_losses).mean()
            total_loss = self._combine_losses(support_loss, meta_loss)

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self._record_channel_selection(iteration)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            source_accuracy = self.test(source_loaders)
            target_accuracy = self.test(target_loader, sparse=True)
            best_accuracy = self._update_best_model(
                target_accuracy,
                best_accuracy,
            )
            history.append(
                [
                    total_loss.detach().item(),
                    support_loss.detach().item(),
                    meta_loss.detach().item(),
                    source_accuracy,
                    target_accuracy,
                    best_accuracy,
                ]
            )

            if (iteration + 1) % self.log_interval == 0 or iteration == 0:
                weights_text = ", ".join(
                    f"{weight:.3f}"
                    for weight in mixed_weights.detach().cpu().tolist()
                )
                print(
                    f"Iter [{iteration + 1:4d}/{self.max_iter}] "
                    f"total={total_loss.item():.4f}, "
                    f"sup={support_loss.item():.4f}, "
                    f"meta={meta_loss.item():.4f}, "
                    f"src={source_accuracy:.2f}, "
                    f"tgt={target_accuracy:.2f}, "
                    f"best={best_accuracy:.2f}, "
                    f"{self.coordination_name}=[{weights_text}]"
                )

            if self._should_early_stop(best_accuracy):
                break

        return best_accuracy, np.asarray(history, dtype=float)

    @staticmethod
    def _class_labels(labels):
        if labels.dim() > 1:
            labels = labels.argmax(dim=1)
        return labels.long()

    def _get_next_batch(self, iterators, loaders, domain_index):
        try:
            inputs, labels = next(iterators[domain_index])
        except StopIteration:
            iterators[domain_index] = iter(loaders[domain_index])
            inputs, labels = next(iterators[domain_index])
        return (
            inputs.float().to(self.device),
            labels.to(self.device),
        )

    def _update_best_model(self, current_accuracy, best_accuracy):
        self.stop += 1
        if self.best_model_state is None or current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            self.best_model_state = copy.deepcopy(self.get_model_state())
            self.stop = 0
        return best_accuracy

    def _should_early_stop(self, best_accuracy):
        if self.early_stop == 0:
            return False
        return self.stop >= self.early_stop or 100 - best_accuracy < 1e-3

    @torch.no_grad()
    def _record_channel_selection(self, iteration):
        selected = (
            self.model.get_selected_channel_indices()
            .detach()
            .cpu()
            .tolist()
        )
        self.channel_selection_counts[selected] += 1
        selected_set = set(selected)
        if self.previous_selection is None:
            jaccard = 1.0
        else:
            union = selected_set | self.previous_selection
            jaccard = len(selected_set & self.previous_selection) / max(
                len(union),
                1,
            )
        self.previous_selection = selected_set
        logits = self.model.channel_logits.detach().cpu()
        self.channel_history.append(
            {
                "iteration": iteration + 1,
                "k": len(selected),
                "selected_channels": selected,
                "selected_logits": [
                    float(logits[index]) for index in selected
                ],
                "all_logits": logits.tolist(),
                "jaccard": jaccard,
            }
        )

    def get_channel_history(self):
        return self.channel_history

    def get_channel_selection_frequency(self):
        denominator = max(len(self.channel_history), 1)
        return (
            self.channel_selection_counts.float() / denominator
        ).tolist()

    def get_channel_summary(self):
        last_channels = (
            self.model.get_selected_channel_indices()
            .detach()
            .cpu()
            .tolist()
        )
        best_channels = None
        best_state = (
            self.best_model_state.get("model", self.best_model_state)
            if self.best_model_state is not None
            else {}
        )
        if "fixed_channel_mask" in best_state:
            best_channels = torch.nonzero(
                best_state["fixed_channel_mask"].detach().cpu(),
                as_tuple=False,
            ).flatten().tolist()
        elif "channel_logits" in best_state:
            best_logits = best_state["channel_logits"].detach().cpu()
            best_channels = torch.topk(
                best_logits,
                k=self.model.num_selected_channels,
            ).indices.sort().values.tolist()
        return {
            "best_top_k": best_channels,
            "last_top_k": last_channels,
            "selection_frequency": self.get_channel_selection_frequency(),
        }

    @torch.no_grad()
    def test(self, data_loaders, sparse=False):
        self.model.eval()
        if not isinstance(data_loaders, (list, tuple)):
            data_loaders = [data_loaders]

        num_correct = 0
        num_samples = 0
        for loader in data_loaders:
            inputs, labels = loader.dataset.get_data()[:2]
            inputs = inputs.float().to(self.device)
            labels = self._class_labels(labels.to(self.device))
            if sparse:
                predictions = self.model.predict_sparse(inputs)
            else:
                predictions = self.model.predict(inputs)
            num_correct += int((predictions == labels).sum().item())
            num_samples += int(labels.numel())
        return 100.0 * num_correct / max(num_samples, 1)

