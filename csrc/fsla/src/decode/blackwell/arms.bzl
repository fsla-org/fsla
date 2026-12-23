"""Blackwell decode arms selected by the decode step's matcher."""

DECODE_KEY = ("channels", "depth", "stamp")
DECODE_KERNEL = "fsla::decode::blackwell::decode_kernel<(int)@cc@, (int)@channels@, (int)@depth@, (int)@stamp@>"
