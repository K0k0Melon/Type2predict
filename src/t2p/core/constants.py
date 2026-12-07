"""Project-wide constants. Change these only with a matching plan.md update."""

from typing import Final

GRID_MINUTES: Final = 15
HORIZON_STEPS: Final = 24  # 6 h at 15 min
LOOKBACK_STEPS: Final = 96  # 24 h at 15 min
STEPS_PER_HOUR: Final = 60 // GRID_MINUTES
STEPS_PER_DAY: Final = 24 * STEPS_PER_HOUR

# Max gap (in grid steps) bridged by causal forward-fill; longer gaps stay missing.
MAX_FILL_STEPS: Final = 2  # 30 min

# Serving-time data sufficiency rules.
MIN_COVERAGE_6H: Final = 0.7
MAX_READING_AGE_MIN: Final = 30

TARGET_LOW_MGDL: Final = 70.0
TARGET_HIGH_MGDL: Final = 180.0
GLUCOSE_MIN_MGDL: Final = 40.0
GLUCOSE_MAX_MGDL: Final = 400.0
MGDL_PER_MMOLL: Final = 18.016

QUANTILES: Final = (0.1, 0.5, 0.9)
COVERAGE_TARGET: Final = 0.8

# PNG text-chunk key carrying ground-truth macros in synthetic meal photos.
PHOTO_TRUTH_KEY: Final = "t2p_meal_truth"

DISCLAIMER: Final = (
    "Educational estimate only - not medical advice and not for diagnosis, treatment, "
    "or medication/insulin dosing decisions. Talk to your care team about your glucose."
)


def mgdl_to_mmoll(v: float) -> float:
    return v / MGDL_PER_MMOLL


def mmoll_to_mgdl(v: float) -> float:
    return v * MGDL_PER_MMOLL
