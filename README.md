# FSLA — Factored Sparse Linear Attention

Factored Sparse Linear Attention (FSLA) uses factored addresses to read and update a recurrent
state. For a fixed layer configuration and batch size, state storage remains constant as the
sequence grows.

The PyTorch layer supports training on full sequences with stateless prefill. For inference,
it can also retain the state across calls to extend a prompt or decode one token at a time.

[Draft preprint](https://github.com/fsla-org/fsla-paper/blob/pdf/generic-preprint.pdf) ·
[Configuration](docs/guides/configuration.md) · [Examples](docs/guides/examples.md) · [Evidence](#evidence) · [Citation](#citation)

## Install

Follow the [wheel instructions](docs/guides/building.md#wheels) for dependency versions, downloads and
checksum verification. Install PyTorch first. Choose the wheels for the same version as your examples.

- **FP64 CPU reference** — Install the pure Python `fsla` wheel with PyTorch and einops. Save
  [cpu_reference.py](tests/integration/cpu_reference.py) and run `python -I cpu_reference.py`.
  It checks two outputs and the state against hand calculations and prints `CPU reference passed`.
- **B200 training and inference** — Use Linux x86-64 with CUDA 13 PyTorch and install both `fsla` and the
  matching `fsla-cu13` plugin. The plugin ships native `sm_100a` code without PTX.
  An unsupported device or a missing plugin raises an error. There is no automatic CPU fallback.

Use the v0.3.2 wheel pair for stateless training and stateful inference. For a local build,
follow the [source instructions](docs/guides/setup.md).

For the B200 pair, install the matching CUDA 13 build of PyTorch first. Then use the versioned
requirements file, which checks both wheel hashes and lets pip resolve dependencies.

```sh
python -m pip install -r https://github.com/fsla-org/fsla/releases/download/v0.3.2/b200.txt
python -m pip check
```

Wheel users need no compiler or Bazel.
The repository does not support `pip install .`.

## Train on a full sequence

Run [train_layer.py](tests/integration/train_layer.py) on a B200 to check gradients with the installed
wheels. For each independent batch, use `layer.train()` and pass BF16 hidden states without a continuation.
The layer returns the projected output and a continuation whose state is `None`. Compute a scalar loss
from the output and call `loss.backward()`. Gradients flow to the inputs if requested and to the trainable
parameters. Stateful continuation and single-token decode are inference operations.

## Continue a prompt on B200

Run [stateful_layer.py](tests/integration/stateful_layer.py) in the wheel environment or copy the code
below. It uses random weights and checks a 65-token prompt, eight more tokens and one decode step.

<!-- BEGIN GENERATED: tools/supported.py --example -->
```python
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Prefill, extend and decode one sequence on a B200."""

import torch

import fsla


@torch.no_grad()
def main() -> None:
    torch.manual_seed(7)
    routing = fsla.Routing(
        widths=(16, 16),
        write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
        read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),),
    )
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).cuda().eval()
    prompt = torch.randn(1, 65, 256, device="cuda", dtype=torch.bfloat16)
    extension = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
    token = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)

    state = layer.new_state(batch=1, device="cuda")
    continuation = fsla.LayerContinuation(state=state)
    for inputs in (prompt, extension, token):
        output, continuation = layer(inputs, continuation=continuation)
        assert output.shape == inputs.shape
        assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
        assert continuation.state is state
    print("Stateful layer passed")


if __name__ == "__main__":
    main()
```
<!-- END GENERATED: tools/supported.py --example -->

**Each call updates the same state in place.** Start a separate sequence with another
`layer.new_state(batch=1, device="cuda")` in a fresh `fsla.LayerContinuation`. A call without live state
runs stateless prefill, even for one token. Its returned continuation holds `state=None`.

If planning raises `fsla.InfeasibleStrategy`, change the bounds and retry with the untouched state.
If execution fails after starting, discard the continuation and all aliases to that state. Replay
the prefix from a fresh state or restore an independent copy. See the [examples guide](docs/guides/examples.md)
for branching, working memory, and direct prefill and decode with custom routing.

## How it works

A write head indexes a grid of slots. A token's write weight for one slot is the product of one coefficient
per level. Two levels of width 256 describe 65,536 slots with 512 coefficients per product. Each read
**sums one or more such products**. All terms share one normalization, giving one output vector per
write head. The [recurrence](docs/specs/semantics/recurrence.md) reads after writing the current token.

Sparse levels can give slots exactly zero weight. A mask lets prefill skip work, but a visited tile can
also contain inactive slots. The number of active slots alone does not predict runtime. Storage includes
every padded slot, even one never visited. The [state format](docs/specs/state/format.md) and
[prefill memory model](docs/specs/interface/execution.md) describe the separate costs of retained state
and temporary buffers.

## Supported configurations

The CUDA layer takes and returns BF16 hidden states.
The [full contract](docs/specs/platform/support.md) lists the parameters accepted by each operation.
The generated table summarizes the compiled implementations. Its ranges are per operation.
A valid end-to-end configuration must satisfy every operation it calls.

<!-- BEGIN GENERATED: tools/supported.py -->
| Kernel | Card | Depth | Level width | Value width (d_v) | Activations | Toolchain | Status |
|---|---|---|---|---|---|---|---|
| `decode` | B200 (`sm_100a`) | 1 to 4 | 16 to 256 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | -- | CUDA 13.5 | built |
| `prefill` | B200 (`sm_100a`) | 1 to 4 | 16 to 256 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | -- | CUDA 13.5 | built |
| `prefill_backward` | B200 (`sm_100a`) | 1 to 4 | 16 to 256 | 8 to 128 | -- | CUDA 13.5 | built |
| `produce_decode` | B200 (`sm_100a`) | 1 to 4 | 1 to 256 | 2 to 256 | softmax, entmax 1.5, entmax 2 | CUDA 13.5 | built |
| `produce_prefill` | B200 (`sm_100a`) | 1 to 4 | 1 to 256 | 2 to 256 | softmax, entmax 1.5, entmax 2 | CUDA 13.5 | built |
| `produce_prefill_backward` | B200 (`sm_100a`) | 1 to 4 | 1 to 256 | 8 to 128 | softmax, entmax 1.5, entmax 2 | CUDA 13.5 | built |
<!-- END GENERATED: tools/supported.py -->

- Use one to four levels with logical widths 1 to 256. Storage rounds each up to a power of two
  with a minimum of 16. Direct prefill takes whole 64-token tiles. The layer handles partial tails.
- For decode, use 1, 2, 4, 8 or 16 read terms per write head. Three terms can serve prefill only.
  A producer's 256-channel output exceeds the direct ops' limit of 128. Both ops require multiples of eight.
- The reference materializes all slots and supports optional write-conditioned decay. CUDA uses no decay.
  Routing quantization, finite state precision and reduction order can change results, including across
  segment boundaries. Use [reference checks](docs/guides/testing.md) on small inputs.

## Evidence

The table describes build coverage. For observed results, match the code revision, binary, device, shape,
routing and measurement boundary in [fsla-results](https://github.com/fsla-org/fsla-results).
[fsla-bench](https://github.com/fsla-org/fsla-bench) runs the comparisons. The
[measurement guide](docs/guides/measurement.md) explains what each timing includes. The CPU example
checks the math. The [GPU examples](docs/guides/examples.md) check inference and gradient flow.
These checks do not measure performance.

## Development

See the [contributor guide](.github/CONTRIBUTING.md)
and [source setup](docs/guides/setup.md). Run the host checks with `bazel test --config=gate //...`.
Use the [kernel guide](docs/guides/implementing-a-kernel.md) to add a hardware family.

| Directory | Contents |
| --- | --- |
| [fsla](fsla/) | Public API, layer, routing, state, execution selectors and reference |
| [csrc/fsla](csrc/fsla/) | CUDA kernels and native dispatch |
| [tests](tests/) | Integration examples and oracle checks. Unit tests live beside their packages. |
| [hardware](hardware/) | Device and operation contracts |
| [measure](measure/) | Measurement workloads and timing entries |
| [tools](tools/) and [bazel](bazel/) | Build tools, generators and checks |
| [docs](docs/README.md) | Guides, specifications and rules |

## Related repositories

These projects support development and research. None is a runtime requirement for the wheels.

| Project | Role |
| --- | --- |
| [fsla-devtools](https://github.com/fsla-org/fsla-devtools) | Shared build, test and timing tools |
| [warpline](https://github.com/fsla-org/warpline) | Hardware facts and compiled kernel analysis |
| [chromatic-recall](https://github.com/fsla-org/chromatic-recall) | Recall experiments |
| [flash-linear-attention, fsla branch](https://github.com/fsla-org/flash-linear-attention/tree/fsla) | Experimental FLA and Hugging Face adapter. The mixer accepts unmasked inputs and carries recurrent state through the FLA cache. |
| [fsla-zoology, fsla-pins branch](https://github.com/fsla-org/fsla-zoology/tree/fsla-pins) | Experimental sequence mixer over the FLA adapter. |
| [fsla-paper](https://github.com/fsla-org/fsla-paper) | Manuscript source |

## Citation

Cite the software version and commit you ran. Cite the [draft manuscript](https://github.com/fsla-org/fsla-paper/blob/pdf/generic-preprint.pdf)
separately when referring to the method. The [original v0.1 draft](https://doi.org/10.5281/zenodo.25274450),
*Factored Sparse Linear Attention: Trading Addressability for State Size*, has its own DOI.

```bibtex
@software{bottum2026fsla,
  title   = {{FSLA}: Factored Sparse Linear Attention kernels},
  author  = {Bottum, Blake},
  year    = {2026},
  version = {0.3.2},
  url     = {https://github.com/fsla-org/fsla}
}

@misc{bottum2026fslaDraft,
  title  = {Factored Sparse Linear Attention: Efficient Access to Large Recurrent States},
  author = {Bottum, Blake},
  year   = {2026},
  note   = {Draft preprint},
  url    = {https://github.com/fsla-org/fsla-paper/blob/pdf/generic-preprint.pdf}
}
```

## License

[Apache-2.0](LICENSE). [NOTICE](NOTICE) includes the MIT attribution for code from flash-linear-attention.
