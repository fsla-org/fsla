"""Intra backward tensor shapes."""

INTRA_BACKWARD_KEY = ("depth", "widest", "channels")
INTRA_BACKWARD_KERNEL = "fsla::intra_backward::blackwell::intra_backward_kernel<(int)@cc@, (int)@depth@, (int)@widest@, (int)@channels@>"
