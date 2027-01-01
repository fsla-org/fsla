"""Compiled parameters of the cooperative Blackwell planning launch."""

CARRY_BACKWARD_PLAN_KEY = ("levels", "share", "window")
CARRY_BACKWARD_PLAN_KERNEL = "fsla::carry_backward_plan::blackwell::carry_backward_plan_kernel<(int)@cc@, (int)@levels@, (int)@share@, (int)@window@>"
