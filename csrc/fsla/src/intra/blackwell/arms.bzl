"""Blackwell intra arms selected by the prefill matcher."""

INTRA_KEY = ("channels", "depth", "widest", "window", "stamp")
INTRA_KERNEL = "fsla::intra::blackwell::intra_kernel<(int)@cc@, (int)@channels@, (int)@depth@, (int)@widest@, (int)@window@, (int)@stamp@>"
