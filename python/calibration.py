"""Images used to choose the 8-bit activation ranges.

Training images only (never validation), with the same preprocessing the phone
uses. Random crops or wrong normalisation here would give wrong ranges.
"""
import random

from common import eval_dataset


def calibration_images(count: int = 100) -> list:
    dataset = eval_dataset("train")
    picks = random.Random(0).sample(range(len(dataset)), count)
    return [dataset[i][0].unsqueeze(0) for i in picks]
