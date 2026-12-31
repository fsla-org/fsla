"""The pullback has one worker shape per aligned width and one bias reduction shape."""

PRODUCE_PREFILL_BACKWARD_KEY = ("width",)
PRODUCE_PREFILL_BACKWARD_BIAS_KEY = ("threads",)
