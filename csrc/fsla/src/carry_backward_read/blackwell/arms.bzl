"""Compiled parameters of the ascending Blackwell scan."""

CARRY_BACKWARD_READ_KEY = ("levels", "share", "window")
CARRY_BACKWARD_READ_KERNEL = "fsla::carry_backward_read::blackwell::carry_backward_read_kernel<(int)@cc@, (int)@levels@, (int)@share@, (int)@window@>"
