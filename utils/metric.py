import torch


class Metric:
    def __init__(self):
        self.reset()

    def reset(self):
        self.totals = {}
        self.weights = {}

        self.examples = 0
        self.covered_examples = 0
        self.skipped_examples = 0

    @torch.no_grad()
    def update_validity(self, valid: torch.Tensor):
        """
        Parameters
        ----------
        valid:
            Boolean candidate feasibility mask.
            Shape: [B, S, V, A, D]

        Returns
        -------
        valid_count:
            Number of objects with at least one feasible candidate.
        """

        batch_size = valid.shape[0]

        flattened_valid = valid.flatten(start_dim=1)
        # [B, S*V*A*D]

        covered = flattened_valid.any(dim=1)
        # [B,]

        valid_count = int(covered.sum().item())

        self.examples += batch_size
        self.covered_examples += valid_count
        self.skipped_examples += batch_size - valid_count

        self.update(
            metrics={
                "valid_fraction": valid.float().mean()
            },
            weight=batch_size
        )

        return valid_count

    @torch.no_grad()
    def update(self, metrics: dict, weight: int):
        """
        Accumulate weighted metric values.

        Parameters
        ----------
        metrics:
            Dictionary containing scalar metric values.

        weight:
            Number of objects contributing to these metrics.
        """

        if weight <= 0:
            return

        for name, value in metrics.items():

            if torch.is_tensor(value):
                value = value.detach().item()

            self.totals[name] = (
                self.totals.get(name, 0.0)
                + float(value) * weight
            )

            self.weights[name] = (
                self.weights.get(name, 0) + weight
            )

    def compute(self):
        """
        Return the accumulated epoch statistics.
        """

        if self.covered_examples == 0:
            raise RuntimeError(
                "No feasible GraspNet candidates found. "
                "Inspect geometry, object scale, and "
                "candidate generation."
            )

        result = {
            name: self.totals[name] / self.weights[name]
            for name in self.totals
        }

        result["coverage"] = (
            self.covered_examples / self.examples
        )

        result["skipped_examples"] = float(
            self.skipped_examples
        )

        return result