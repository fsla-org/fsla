# `tools/toolchains.py` — the toolchain

Mirrors `tools/toolchains.py`. A **toolchain** is one exact assembler a fatbin is built under, with the disassemblers
and the sanitizer that read it. It is fsla-devtools' CUDA toolkit pin (`pins/cuda_toolkit_pin.json`,
`@fsla_devtools//pins:cuda_toolkit_pin.json`), the very pin the graph's toolkit (`@cuda_tools`) is unpacked from, so the
toolkit and the facts that name it are one file. Everything that asks "which compiler" reads it through this module:
`tools/supported.py`, the sanitizer lane and the graph's record action (`bazel/record.py`). Rule 1
is one function here, `rule1`, the graph's record action's (docs/guides/build-graph.md#gates).

## The pin's fields

| field | meaning |
|---|---|
| `version_texts.ptxas` | the whole `ptxas --version` output, whitespace-normalized: the string closed-world rule 1 compares |
| `version_texts.cuobjdump`, `version_texts.nvdisasm` | each its whole `--version` output: the disassemblers the binary gates read with, which rule 1 compares the same way (`rule1`'s `readers`) |
| `version_texts.compute-sanitizer` | compute-sanitizer's whole `--version` text: fsla-devtools' sanitizer lane (`fsla_devtools.sanitize`) refuses another release's, so a binary is read with the toolkit that built it |
| `cuda_major` | the CUDA major torch must be built for; torch's extension builder only refuses another major once it compiles, the build refuses before. The toolchain's name is `cu<major>` (`fsla_cu13`, the binary plugin) |
| `torch_index` | the PyTorch wheel index serving torch for that major |

fsla-devtools' own tests hold the texts to the pin's release (`version_string`) and the index to its major. The built
architectures are not the pin's: they are the hardware registry's (`hardware.registry.built`).

## Reading it

The build takes no toolchain parameter: the pin is the choice. An action reads it as a declared input (`load(path)`:
the record action's `--pin`, the support tables' genrules, the sanitizer lane's `--pin`); a tool run in the checkout reads the machine's fsla-devtools checkout's (`pinned()`), the one the front door
hands the graph. A second spelling of the choice would be one that can disagree with the compiler that actually runs. A
lint that checks a built binary takes the toolchain from that binary's own `BUILD_CONFIG["ptxas"]`, never from whatever
toolkit the checking host has.

`fsla_cu13/_build_config.py` records the toolchain's name beside its `ptxas`, and `tools/supported.py` writes one README row
per (toolchain, built architecture).

No tool here reads an object's SASS: the library's listings are warpline's (`//:listing`, `warpline_listing`), on the
graph's toolkit.

Changing the toolchain is [`../../bringup.md`](../bringup.md#changing-the-toolchain).
