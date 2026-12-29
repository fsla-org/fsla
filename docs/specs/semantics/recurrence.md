---
id: semantics/recurrence
spec: The family computes a gated linear-attention recurrence over a factored sparse leaf space, defined by the fp64 oracle.
applies-to:
  - "fsla/oracle/naive.py"
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
---
## What

Once the routing is materialized it is textbook gated linear attention: one state row a leaf, a diagonal gate, a
rank-one deposit, a linear readout. `fsla/oracle/naive.py`'s `naive_fsla`, in fp64, is written as exactly that and is the
executable specification; every kernel is an optimization of it, never a second definition.

Symbols: `B` batch, `H_w` write heads, `G` terms per read, `T` tokens, `D` routing levels, `B_l` the
width of level `l`, `N = prod_l B_l` leaves, `d_v` the value width, `W` the window in tokens.
For one batch item and write head w, there is one read with G terms indexed by g, 0 ≤ g < G. Let q be the
masked byte divided by 255, r the term's product of level scales and k the fully scaled masked write digit.

    W[t,n]    = prod_l k[t,l,d_l(n)]
    R[t,n]    = sum_g r[t,g] prod_l q[t,g,l,d_l(n)]
    keep[t,n] = (1 - rate[n]) ^ c[t,n]                       the diagonal gate
    S[t,n,:]  = keep[t,n] S[t-1,n,:] + W[t,n] v~[t,:]        the rank-one deposit
    z[t,:]    = sum_n R[t,n] S[t,n,:]                        read after write
    y[t,:]    = z[t, 0:d_v] / (z[t, d_v] + eps)              one ratio per write head

The levels on either side are nonnegative and can have arbitrary magnitude. Scaling one read
term changes its relative contribution. Scaling all terms together changes the mass relative to
epsilon. Each learned gain is already included once in the corresponding product.

A sum of G nonnegative Kronecker products has nonnegative tensor rank at most G. Equal or proportional
terms can lower the rank. The fp64 oracle sums the fully scaled products over g before reading the state.
A kernel may equivalently sum the G unnormalized contributions of that same state. The denominator
includes eps once, even when several terms select the same leaf. A zero factor removes just that term.
If all factors are zero the result is zero. G = 1 reduces to one product and one ratio.

`d_l(n)` is leaf `n`'s digit at level `l`; `v~` is the value row with a column of ones, so the denominator is the same
recurrence run on ones -- one state, one readout, `d_v + 1` logical columns. The production recurrence uses `keep = 1`. Only the FP64 reference can
use a per-leaf `rate` built from dials and `c` the leaf's share of the token's write ([decay](../interface/decay.md)). There is no query, key or feature map
apart from the routing: the routing is the addressing.

A call's tokens are cut into fixed windows of `W`, global to every unit of work. The carry computes each window's readout
against the state as of the window's start and then folds the window's writes; the pairs inside one window are the
intra's. For each term, `inter(W) + intra(W)` is independent of the window width before normalization.
The joint ratio follows the sum of both contributions across all G terms of the write head.

## Why

Blake (2026-12-15): "ok lets use read_terms".

Blake (2026-12-15): "GQA itself will always result in those heads being merged anyway, so it's a question of how we want that merge."

Blake (2026-12-15): "This idea basically solves the biggest issue of the system, which is the factorized read only being able to sharply address one exact leaf. Now it can address up to G."

The oracle is the truth: the fp64 oracle and the kernel-against-oracle test are the project's two most important
artifacts, protected and written plainly (Blake, 2026-08-04).
