"""The Blackwell readout serves every call with its unstamped arm."""

READOUT_KEY = ("stamp",)
READOUT_KERNEL = "fsla::readout::blackwell::readout_kernel<(int)@cc@, (int)@stamp@>"
