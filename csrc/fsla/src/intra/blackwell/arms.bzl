"""Blackwell intra arms selected by the prefill matcher."""

INTRA_KEY = ("channels", "depth", "gram_steps", "window", "stamp")
INTRA_KERNEL = "fsla::intra::blackwell::intra_kernel<(int)@cc@, (int)@channels@, (int)@depth@, (int)@gram_steps@, (int)@window@, (int)@stamp@>"
