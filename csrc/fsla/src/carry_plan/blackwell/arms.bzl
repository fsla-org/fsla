"""Compiled parameters of the cooperative Blackwell planning launch."""

CARRY_PLAN_KEY = ("levels", "share", "window", "stamp")
CARRY_PLAN_KERNEL = "fsla::carry_plan::blackwell::carry_plan_kernel<(int)@cc@, (int)@levels@, (int)@share@, (int)@window@, (int)@stamp@>"
