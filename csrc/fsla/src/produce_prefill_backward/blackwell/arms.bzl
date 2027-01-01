"""Arm keys for the components of the Blackwell producer pullback."""

PRODUCE_PREFILL_BACKWARD_KEY = ("width",)
PRODUCE_PREFILL_BACKWARD_BIAS_KEY = ("threads",)
PRODUCE_PREFILL_BACKWARD_HIDDEN_KEY = ("words", "packed")
PRODUCE_PREFILL_BACKWARD_WEIGHT_KEY = ("words", "width", "packed")

PRODUCE_PREFILL_BACKWARD_KERNEL = "fsla::produce_prefill_backward::blackwell::produce_prefill_backward_kernel<(int)@cc@, (int)@width@>"
PRODUCE_PREFILL_BACKWARD_AUX = {
    "produce_prefill_backward_bias": ("bias", PRODUCE_PREFILL_BACKWARD_BIAS_KEY),
    "produce_prefill_backward_hidden": ("hidden", PRODUCE_PREFILL_BACKWARD_HIDDEN_KEY),
    "produce_prefill_backward_pack": ("pack", ("threads",)),
    "produce_prefill_backward_weight": ("weight", PRODUCE_PREFILL_BACKWARD_WEIGHT_KEY),
}
