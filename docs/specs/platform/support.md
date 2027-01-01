---
id: platform/support
spec: The contract, kernel by kernel -- every run-time context each kernel accepts, a fact a column -- generated from hardware/ and held by the gate.
applies-to:
  - "hardware/kernels/**"
  - "tools/supported.py"
---
## What

Every run-time context each kernel accepts, a fact a column, as the contract (`hardware/kernels/<kernel>/descriptors`)
states it and the build guarantees an arm for (`arms_gen`): a fact's values are points or a `lo..hi` range, a level's
width a `width_bits_<l>` log2 (0 where the call has no such level), a code its schema's unit
(`hardware/kernels/<kernel>/schema.json`). The README's table is the summary of these in a reader's terms. Both are
**generated** by `tools/supported.py` (`bazel run //:support_update` writes this page's block; the gate's `//:support`
fails if it drifts): change the contract, not the table.

<!-- BEGIN GENERATED: tools/supported.py --contract -->
**`decode`**

| Compute capability | GPUs | d_v | levels | batch_heads | read_terms | width_bits_1 | width_bits_2 | width_bits_3 | width_bits_4 | stored_level_1 | stored_level_2 | stored_level_3 | stored_level_4 | stamp | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | 1, 2, 3, 4 | 1..536870911 | 1, 2, 4, 8, 16 | 4..8 | 0, 4..8 | 0, 4..8 | 0, 4..8 | 1, 1..2, 1..3, 1..4 | 0, 1..2, 1..3, 1..4 | 0, 1..3, 1..4 | 0, 1..4 | 0 | `cu13` | ptxas 13.5.37 | built |

**`prefill`**

| Compute capability | GPUs | d_v | levels | tokens | batch_terms | stateful | width_bits_1 | width_bits_2 | width_bits_3 | width_bits_4 | stored_level_1 | stored_level_2 | stored_level_3 | stored_level_4 | stamp | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | 1, 2, 3, 4 | 1..2147483647 | 1..536870911 | 0..1 | 4..8 | 0, 4..8 | 0, 4..8 | 0, 4..8 | 1, 1..2, 1..3, 1..4 | 0, 1..2, 1..3, 1..4 | 0, 1..3, 1..4 | 0, 1..4 | 0 | `cu13` | ptxas 13.5.37 | built |

**`prefill_backward`**

| Compute capability | GPUs | d_v | levels | tokens | batch_terms | stateful | width_bits_1 | width_bits_2 | width_bits_3 | width_bits_4 | stored_level_1 | stored_level_2 | stored_level_3 | stored_level_4 | read_terms | write_heads | logical_tokens | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 8..128 | 1, 2, 3, 4 | 64..2147483584 | 1..536870911 | 0..1 | 4..8 | 0, 4..8 | 0, 4..8 | 0, 4..8 | 1, 1..2, 1..3, 1..4 | 0, 1..2, 1..3, 1..4 | 0, 1..3, 1..4 | 0, 1..4 | 1..16 | 1..536870911 | 1..2147483647 | `cu13` | ptxas 13.5.37 | built |

**`produce_decode`**

| Compute capability | GPUs | levels | width_1 | width_2 | width_3 | width_4 | read_terms | write_heads | hidden | d_v | batch_terms | solve_softmax | solve_entmax_15 | solve_entmax_2 | copy_tied | stamp | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 1, 2, 3, 4 | 1..256 | 0, 1..256 | 0, 1..256 | 0, 1..256 | 1..16 | 1..2147483647 | 8..2147483647 | 2..256 | 1..536870911 | 0..1 | 0..1 | 0..1 | 0..1 | 0 | `cu13` | ptxas 13.5.37 | built |

**`produce_prefill`**

| Compute capability | GPUs | levels | width_1 | width_2 | width_3 | width_4 | read_terms | write_heads | hidden | d_v | tokens | batch_terms | solve_softmax | solve_entmax_15 | solve_entmax_2 | copy_tied | save_for_backward | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 1, 2, 3, 4 | 1..256 | 0, 1..256 | 0, 1..256 | 0, 1..256 | 1..16 | 1..2147483647 | 8..2147483647 | 2..256 | 1..2147483647 | 1..536870911 | 0..1 | 0..1 | 0..1 | 0..1 | 0..1 | `cu13` | ptxas 13.5.37 | built |

**`produce_prefill_backward`**

| Compute capability | GPUs | levels | width_1 | width_2 | width_3 | width_4 | read_terms | write_heads | hidden | d_v | tokens | batch_terms | solve_softmax | solve_entmax_15 | solve_entmax_2 | copy_tied | edges | logical_tokens | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_100a` | B200 | 1, 2, 3, 4 | 1..256 | 0, 1..256 | 0, 1..256 | 0, 1..256 | 1..16 | 1..2147483647 | 8..2147483647 | 8..128 | 64..2147483584 | 1..536870911 | 0..1 | 0..1 | 0..1 | 0..1 | 0..31 | 1..2147483647 | `cu13` | ptxas 13.5.37 | built |
<!-- END GENERATED: tools/supported.py --contract -->

## Why

The contract is what is supported; this table is generated from it, never written ([contract](contract.md)).
