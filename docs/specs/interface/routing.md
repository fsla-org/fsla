---
id: interface/routing
spec: A layer's routing is declared once -- one topology, a flat activation a level, one read with G terms -- and the layer owns every weight it implies.
applies-to:
  - "fsla/routing/**"
  - "fsla/layer.py"
---
## What

```python
Routing(topology=(256, 256),
        write=RoutingTerm((entmax(1.5), softmax()), gain=True),
        read=(RoutingTerm((softmax(), entmax(1.5))),
              RoutingTerm((softmax(), entmax(1.5)), gain=False)))
```

`topology` lists the widths outermost first. A `RoutingTerm(levels, gain=None)` declares a product of level
activations and one optional learned magnitude. <a id="read-tuples"></a>`write` is one such product and
`read` is a nonempty tuple of them. Each write head has one read with `read_terms = len(read)` summands.
A read of G terms has nonnegative rank at most G. Its output has one joint normalization.

Each term has one entry per level. A write entry is an activation. A read entry is an activation or
`tied()`. <a id="tied-copies"></a>A tied entry takes the write activation's solve and digits before any gain.
Each term has its own materialized rows and scale. Tying level zero leaves the two gains independent.

Both sides accept nonnegative activations without a sum constraint. Construction checks that every
activation has a nonnegative registry row and a producer solve, every term has the declared depth and
each width is between 1 and 256. <a id="untied-zeros"></a>Untied read and write entries may both make
exact zeros. Their supports need not overlap.

The default for each gain is on exactly when all its level activations have `simplex=True` in
`fsla/routing/activations.py`, after resolving ties. A caller can explicitly enable or disable any gain,
including enabling it on a term that already carries magnitude. A disabled gain contributes a factor
of one and has no projection column or bias.

<a id="route-w"></a>Per write head, `route_W` projects the write levels, then each read term's untied levels,
then the enabled gains in write and read-term order. Its shape is `[H_w, columns, hidden]`. The
`RouterLayout` derives these offsets and widths from the declaration. <a id="one-bias"></a>The optional
`bias=True` adds `route_bias` only to the activation columns. Each gain column uses only its own
`gain_bias`. A gain is `softplus(logit + bias)` per token and head. The optional `gain_bias_init`
sets a common positive starting value at zero logits. Without it the initial bias is zero.
The projection reads a cast copy of `route_W` when no gradient flows, remade when the parameter's
version, storage, device or dtype moves (`fsla/_inference_copy.py`). A cached projection weight is
published with an event after its cast and any padding. Another stream waits for that event and
records its use of the storage. A copy created during graph capture stays private to the graph.

PRODUCTION LIVES IN THE FRAMEWORK: a new kind of production is added as its activation's registry row, its solve in the
producer, its reference and its oracle; there is no duck-typed producer and the layer takes no callable feature map. A level
from a production naming none of our activations is opaque (`Topology.opaque` with the widths and `read_terms`).

## Why

Blake (2026-12-15): "I do agree we need to generalize, since per term magnitudes now correctly matter, and I don't think we actually care about the simplex anymore".

Blake (2026-12-15): "I agree gain belongs to term".

Blake (2026-12-15): "ok lets use read_terms".

Blake (2026-11-27): "its not worth it. just have a flat activation for each pattern"; the producer is a declared
configuration (2026-09-29).

Blake (2026-11-27), on refusing an untied zero-making read over a zero-making write level: "should we just drop that allow
people to be unwise? there is no techical constraint right".
