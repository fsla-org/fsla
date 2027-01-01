"""Blackwell produce_prefill arms."""

PRODUCE_PREFILL_KEY = ("save_for_backward",)
PRODUCE_PREFILL_KERNEL = "fsla::produce_prefill::blackwell::produce_prefill_kernel<(int)@cc@, (int)@save_for_backward@>"
