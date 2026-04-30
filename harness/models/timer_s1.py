"""
Timer-S1 wrapper.
Checkpoint: "thuml/timer-base-84m" (or thuml/Timer-TSFM)
Also loaded via AutoModelForCausalLM with trust_remote_code=True.

Timer-S1 has the same architecture family as Sundial; this wrapper
reuses the same hook-based approach.
"""
from .sundial import SundialWrapper


class TimerS1Wrapper(SundialWrapper):
    """
    Timer-S1 uses the same HuggingFace / trust_remote_code API as Sundial.
    Default checkpoint: "thuml/timer-base-84m"
    """
