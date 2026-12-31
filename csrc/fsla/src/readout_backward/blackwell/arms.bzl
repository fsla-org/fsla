"""A subgroup owns one row of joint derivatives."""

READOUT_BACKWARD_KEY = ("lanes",)
READOUT_BACKWARD_KERNEL = "fsla::readout_backward::blackwell::readout_backward_kernel<(int)@cc@, (int)@lanes@>"
