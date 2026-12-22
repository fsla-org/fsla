"""Blackwell producer arms selected by the producer's matcher."""

PRODUCE_KEY = ("residues", "decode", "stamp")
PRODUCE_KERNEL = "fsla::produce::blackwell::produce_kernel<(int)@cc@, (int)@residues@, (int)@decode@, (int)@stamp@>"
