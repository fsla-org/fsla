# Using FSLA with PyTorch

Install the [wheels](building.md#wheels) first. Save each linked Python file from the same revision
as the wheels. In your environment, run the file from outside the checkout with Python's isolated
mode so a local source tree cannot shadow the installed package.

| Example | Command | Expected output |
| --- | --- | --- |
| [CPU reference](../../tests/integration/cpu_reference.py) | `python -I cpu_reference.py` | `CPU reference passed` |
| [Stateless training on B200](../../tests/integration/train_layer.py) | `python -I train_layer.py` | `Stateless backward passed` |
| [Stateful layer on B200](../../tests/integration/stateful_layer.py) | `python -I stateful_layer.py` | `Stateful layer passed` |
| [Direct operations on B200](../../tests/integration/low_level.py) | `python -I low_level.py` | `Low-level inference passed` |

[Configure the layer](configuration.md) to choose routing, state dimensions and a prefill budget.

## Check the recurrence by hand

The CPU example uses the core package alone with PyTorch and einops. Call
`fsla.naive_fsla(v, read_levels, write_levels, topology, decay=None, output_final_state=True)`.
For batch size B, length T, H write heads and G read terms per head, the shapes are

| Tensor | Shape |
| --- | --- |
| Values and output | [B, T, H, value width] |
| Write coefficients for each level | [B, T, H, level width] |
| Read coefficients for each level | [B, T, H × G, level width] |
| Final reference state | [B, H, product of level widths, value width + 1] |

The example has one head, one term, two values and a 2 × 2 grid. Both tokens write to outer
digit 0. The first puts 2 in inner digit 0, the second puts 6 in inner digit 1. Each deposits
one unit of mass. Both reads select the entire first row after the current write. With ε = 0.00001,
the results are 2 / (1 + ε) and (2 + 6) / (2 + ε). The final four slots hold (value, mass) pairs
(2, 1), (6, 1), (0, 0), (0, 0).

The function returns a pair of FP64 tensors. With the default `output_final_state=False`, the second
item is `None`. Pass a returned tensor as `initial_state` for another reference call. Keep examples
small because the reference expands the entire grid for each token. Its optional
[decay](../specs/interface/decay.md) applies to the reference only.

## Differentiate a full sequence

The training example runs the CUDA layer on a 65-token batch in training mode. It calls
`loss.backward()` on the mean squared output and checks the input and parameter gradients.
Each call starts from an empty state. Supply the entire sequence without a continuation.
The layer handles any internal splitting. To accumulate gradients across independent batches,
call backward on each loss before the optimizer step.

## Keep one continuation per sequence

The layer example calls `fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32)` in evaluation mode
with gradients disabled. Supply BF16 CUDA inputs of shape [batch, tokens, hidden size].
Autocast does not relax this requirement. Each `layer(inputs, continuation=continuation)` returns
a BF16 tensor of the same shape and a `fsla.LayerContinuation`.

- Start each independent batch with a new state. Keep the same sequence order across calls.
  The prompt and its multi-token extension use prefill. One token with a live state uses decode.
- To branch from a shared prefix, wrap `state.clone()` in a new continuation **before** advancing either
  branch. Two wrappers around the same state still share all updates. Order reads and writes on the
  same stream or supply stream dependencies. A writer must wait for outstanding clones and
  materializations. Their reads keep the source allocation alive until the copies finish.
- Omitting the continuation requests stateless prefill. For a stateful call, a planning rejection
  leaves the state unchanged. A failed launch or a delayed CUDA error can leave a partial update.
  Discard every alias or restore a known good clone before retrying. See the
  [continuation contract](../specs/interface/continuation.md).

### Budget for retained state and prefill separately

Multiply batch size, write head count and the product of the padded level widths. Each resulting
slot costs 3 × V + 8 bytes, where V is the value width rounded up to a multiple of 32.
A level rounds up to a power of two with a minimum of 16. The example therefore retains
1 × 2 × 16 × 16 × (3 × 32 + 8) = 53,248 bytes of [state storage](../specs/state/format.md).
Each clone adds the same amount. This excludes parameters, outputs, scratch and allocator overhead.

For a 512 MiB prefill budget, pass `execution=fsla.maximize_tokens_within_budget(512 * 2**20)`
to the constructor. The [estimate](../specs/interface/execution.md) counts the peak live tensor
storage allocated by the call, including the returned output, input copies and temporary state.
It excludes existing parameters, caller inputs, supplied continuation storage, allocator overhead
and external library workspace.

The selector can split heads and token ranges. Token splits fall on whole windows with a possible
shorter final range. The full output must still fit. If no plan fits the budget, the selector
raises `fsla.InfeasibleStrategy`. A fitting estimate cannot guarantee allocation.

## Supply custom routing

The [direct example](../../tests/integration/low_level.py) uses only public imports. It creates random
nonnegative coefficients and uses the same levels for read and write. It takes these steps.

1. Pad the 65 real tokens with 63 zero rows in **both** the coefficients and raw BF16 values.
   Passing zero-valued hidden states through a projection can still produce nonzero routing.
   Padding after routing makes each extra write contribute zero mass.
2. Call `fsla.RouteFactors.from_levels(topology, read, write)` with floating levels in the table's logical
   order. Flatten each read head's G terms with the term index varying fastest. The factory quantizes each
   row and pads level widths. Keep coefficients finite and nonnegative. Ensure products fit
   [FP32](../specs/precision/formats.md#scale-range).
3. Use `fsla.masks_and_density(routes)` to get the prefill masks and density. A zero mask bit promises
   a zero digit. An absent mask means dense. [Density](../specs/interface/density.md) guides scheduling.
4. Allocate `fsla.dense_state(topology, batch=1, write_heads=1, d_v=32, device="cuda")` once.
   Call `fsla.prefill(routes, values, masks, density, state=state)` and keep only the first 65 rows of
   the returned 128-token output. A slice retains the allocation. Clone it if you need to free the tail.
   Omitting state returns `(output, None)`.
5. Build the next token's bundle with `decode=True` and call `fsla.decode_step(routes, values, state)`.
   This call takes compact rows for a single token and no masks. Reuse the same state object,
   topology, storage order, batch, heads, device and channel width. Both stateful calls return
   the BF16 output shaped like the supplied values and the same updated `fsla.FSLAState`.

The [direct ops](../specs/interface/op.md) expect contiguous, aligned inputs. For example, a value
width of 7 fails. Pad values to 8 channels for both calls, allocate state at that width and trim the
output to 7 channels. The layer handles this automatically through its projections.

## Compatibility and support

Use names exported by [the package root](../../fsla/__init__.py), listed by `fsla.__all__`.
During 0.x, patches preserve compatibility. A minor release may change the public API with explicit
migration guidance. From 1.0 onward, breaking public API changes require a major version.
Read the release notes before upgrading. Keep the core and plugin versions
identical and rebuild live state from the input prefix after upgrading. Internal modules,
producer helpers and serialized kernel buffers carry no such compatibility guarantee.

For a reproducible failure on the CPU reference or the B200 training or inference configuration, open a
[project issue](https://github.com/fsla-org/fsla/issues). Include the smallest script and seed,
expected and observed outputs, package versions, OS, card and driver where relevant, routing,
tensor shapes, dtypes and call boundaries. Specify whether the state started empty or already
contained a prefix. Downstream adapters have their own interfaces and support policies.

From source, run `bazel test --config=gate //tests/integration:test_examples //fsla/tests:test_api_contract`
for the host checks. On a configured B200 worker, the corresponding training and inference test is
`bazel test --gpu_work //tests/integration:test_examples_device`.
