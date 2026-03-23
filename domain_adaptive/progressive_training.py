from __future__ import annotations

import random


class ProgressiveTraining:
    """Schedule easy->medium->hard difficulty over epochs."""

    def __init__(self, total_epochs: int = 400):
        self.total_epochs = int(total_epochs)
        self.stages = [
            (0, max(1, int(total_epochs * 0.25)), "easy"),
            (max(1, int(total_epochs * 0.25)), max(2, int(total_epochs * 0.65)), "medium"),
            (max(2, int(total_epochs * 0.65)), total_epochs + 1, "hard"),
        ]

    def get_difficulty(self, epoch: int) -> str:
        for start, end, diff in self.stages:
            if start <= epoch < end:
                return diff
        return "hard"

    def get_difficulty_ratio(self, epoch: int) -> dict[str, float]:
        if epoch < int(self.total_epochs * 0.2):
            return {"easy": 1.0, "medium": 0.0, "hard": 0.0}
        if epoch < int(self.total_epochs * 0.3):
            return {"easy": 0.5, "medium": 0.5, "hard": 0.0}
        if epoch < int(self.total_epochs * 0.6):
            return {"easy": 0.0, "medium": 1.0, "hard": 0.0}
        if epoch < int(self.total_epochs * 0.7):
            return {"easy": 0.0, "medium": 0.5, "hard": 0.5}
        return {"easy": 0.0, "medium": 0.0, "hard": 1.0}

    def sample_difficulty(self, epoch: int) -> str:
        ratio = self.get_difficulty_ratio(epoch)
        choices = list(ratio.keys())
        probs = list(ratio.values())
        return random.choices(choices, weights=probs, k=1)[0]

