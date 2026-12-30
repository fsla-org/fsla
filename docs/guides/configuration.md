# Configure a recurrent attention layer

This example needs only the core wheel and PyTorch. It constructs the same layer as the
[stateful example](../../tests/integration/stateful_layer.py) and allocates its state on CPU.

```python
import fsla

routing = fsla.Routing(
    widths=(16, 16),
    write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
    read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),),
)
layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).eval()
state = layer.new_state(batch=1, device="cpu")
assert tuple(state.shape) == (1, 2, 256, 33)
print("Configuration passed")
```

## Choose the grid and reads

The two levels address 16 × 16 = 256 logical slots per write head. Storage rounds each width
up to a power of two, at least 16. For example, widths 12 and 17 describe 204 logical slots
and occupy 16 × 32 = 512 physical slots. Widening one level multiplies the whole state.

Each write head owns its own state. The example has two heads and one read term per head.
Adding a term adds another address distribution over the same head's slots. It increases
read work without duplicating the state. Here writes use entmax on the first level and
softmax on the second. Reads reverse that order. Entmax can assign exact zeros. Scaling
routing logits up can concentrate mass and reduce the active support. The effect depends on
the inputs and weights. Synthetic timings do not establish training or retrieval quality.

## Size the state and the call separately

For batch B, write heads H, padded grid size N and value width V rounded up to a multiple of
32, [state storage](../specs/state/format.md) takes B × H × N × (3V + 8) bytes.
This example uses 53,248 bytes. Each clone uses another 53,248 bytes.

A prefill budget covers the returned tensor and other allocations live at the peak, including
private state and any required input copy. Caller inputs, parameters and supplied state are
already live and excluded. The paper's eager allocator peak includes those live allocations.
Neither number promises that a GPU has enough free memory.

For a full BF16 layer output, first reserve two bytes per batch item, token and hidden channel.
A 65,536-token prompt at batch one and width 2,048 needs 256 MiB for that result alone.
To recalculate a budget, use the actual call context inside the selector. This selector keeps
the default plan's modeled peak as its ceiling and maximizes the span within that ceiling.

```python
def select(context):
    plan = fsla.default_execution(context)
    budget = fsla.working_memory_bytes(context, plan)
    return fsla.maximize_tokens_within_budget(budget)(context)
```

Pass `execution=select` to the layer. To impose a fixed ceiling instead, pass
`execution=fsla.maximize_tokens_within_budget(512 * 2**20)`. A budget below the result size
cannot fit and raises `fsla.InfeasibleStrategy`. Among choices with equal minimum peak storage
the [default policy](../specs/interface/execution.md) prefers longer spans, then more concurrent
writers, then head-first execution.

## Continue a sequence

For fast inference, move the layer to a B200, create its state on that device and supply BF16
hidden states with gradients disabled. Pass `fsla.LayerContinuation(state=state)` to keep the
prompt's state. Reuse the returned continuation for the next chunk or single-token decode.
Omit it for output-only prefill. Give independent sequences independent states. See the
[examples](examples.md) for a complete call and the separate CPU FP64 reference.
