"""Compiled parameters of the descending Blackwell scan."""

CARRY_BACKWARD_WRITE_KEY = ("levels", "share", "window")
CARRY_BACKWARD_WRITE_KERNEL = "fsla::carry_backward_write::blackwell::carry_backward_write_kernel<(int)@cc@, (int)@levels@, (int)@share@, (int)@window@>"
