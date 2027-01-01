"""Arm keys for the components of the Blackwell producer pullback."""

PRODUCE_PREFILL_BACKWARD_KEY = ("width",)
PRODUCE_PREFILL_BACKWARD_BIAS_KEY = ("threads",)
PRODUCE_PREFILL_BACKWARD_HIDDEN_KEY = ("words", "packed")
PRODUCE_PREFILL_BACKWARD_WEIGHT_KEY = ("words", "width", "packed")
