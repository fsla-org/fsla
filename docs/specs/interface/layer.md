---
id: interface/layer
spec: The layer `FSLA(routing, *, hidden_size, num_heads, d_v, execution)` owns the projections, checks descriptor coverage and returns its continuation.
applies-to:
  - "fsla/layer.py"
  - "fsla/projections.py"
---
## What

`forward(hidden_states, continuation=None) -> (y, LayerContinuation)`. `num_heads` are the WRITE heads `H_w` (the
state's, the values', `route_W`'s and `v_proj`'s). Each head has `G = len(routing.read)` terms. For each head
the producer supplies G terms of a single read. The op sums their contributions before normalization, so `o_proj`
takes `num_heads * d_v` logical inputs in write-head order. `d_v` defaults to 64. Construction accepts positive integers.
The inference kernels take padded widths through 128.

Prefill and decode require `torch.bfloat16` hidden states and return `torch.bfloat16` outputs.
The layer raises `TypeError` for any other input dtype before selecting a strategy or touching the state.
This also applies under autocast. A head block reads the same hidden states as every other block,
so converting inside the producer would repeat that work for each block.

The layer stores the weights of `v_proj` and `o_proj` at `op_d_v` per head, rounded up to 8. Zero rows in the
value projection and zero columns in the output projection let both use the op's physical width directly
([two contracts](two-contracts.md#unaligned-edge)).

Initialization draws the logical linear weights with their logical fan-in. Checkpoints keep the names
`v_proj.weight` and `o_proj.weight` and the logical width `num_heads * d_v`. Saving strips each head's padding.
Loading restores it, including when assigning parameters. Native projections use contiguous bf16 weights and
fp32 biases. Device moves preserve these dtypes and an explicit double-precision conversion serves the reference.

The routing projection includes one trailing column for each enabled gain, in write then read-term order.
Each `RoutingTerm` controls its own gain. The layer has no global gain flag.

`v_proj` and `o_proj` are bf16 GEMMs with cuBLAS's fp32 compute type; `v_proj`'s bf16 output is the value operand as it is,
narrowed once at the projection. The op returns `y` in bf16 and `o_proj` reads it directly, even under fp16 autocast. Decode
is one token of a carried sequence with no host read inside -- the producer's launch, the decode step, the output
projection -- capturable in a CUDA graph. Training requires the complete
[backward contract](../kernels/prefill-backward.md). An owed descriptor refuses the entire call
before the first projection, including under no_grad. Training never advances a supplied continuation.
Evaluation also refuses gradient-bearing operands, including a trainable output weight when the call
uses it. Run inference under `torch.no_grad()` or with all participating operands frozen.
Token-first projection writes each range into its slice of the final output. In a batch, consecutive
sequences in that slice remain separated by the full prompt pitch.

### Prefill execution

`execution` selects a [traversal](execution.md) from the call's immutable metadata before the first projection.
A single token with a live state takes decode. Every other forward takes prefill.
A prefill budget includes live storage for its returned tensor. The selector excludes the caller's
input and any supplied continuation.

```python
def choose(context: fsla.ExecutionContext) -> fsla.ExecutionStrategy:
    if context.training is not None:
        return fsla.default_execution(context)
    if context.length <= 65_536:
        return fsla.HeadFirst()
    choices = (fsla.HeadFirst(max_tokens=65_536), fsla.TokenFirst(max_tokens=65_536))
    return min(choices, key=lambda choice: fsla.working_memory_bytes(context, choice))

layer = fsla.FSLA(routing, hidden_size=2048, num_heads=4, execution=choose)
```

## Why

Blake (2026-12-15): "Yes, one vector per write head".

Blake (2026-11-28): "everyone uses bf16 right. lets just be simple and use raw bf16"; the op returns bf16 "it needs to
compute that anyway, and hand back bf16 i guess".
