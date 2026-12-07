"""An offending file: it runs a disassembler, reads SASS text and imports warpline."""
import re
import subprocess

from warpline import command

LISTING = subprocess.run(["cuobjdump", "-sass", "lib.so"], capture_output=True, text=True).stdout
OFFSETS = re.compile(r"/\*[0-9a-f]{4}\*/\s+(\w+)")
FAMILIES = {"HFMA2": 1}
COMMAND = command
