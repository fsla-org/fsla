"""Blackwell carry arms selected by the prefill matcher."""

CARRY_KEY = ("levels", "share", "window", "stamp")
CARRY_KERNEL = "fsla::carry::blackwell::carry_kernel<(int)@cc@, (int)@levels@, (int)@share@, (int)@window@, (int)@stamp@>"
