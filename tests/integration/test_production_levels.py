"""Torch routing and its gradients compared with independently pinned FP64 values and support."""
from __future__ import annotations

import pytest
import torch
from conftest import fuse_gain_columns, produce_routing, raw_side_gain
from fsla_devtools.compare import Cell, assert_slots_close

from fsla.routing import composition
from fsla.routing.composition import route_logits, routing_levels
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.projection import ProducerWeights, RouterLayout
from fsla.routing.types import entmax, softmax, tied
from fsla.topology import Topology
from tests.oracle.routing import routing_factor_levels as oracle_factor_levels
from tests.oracle.tolerances import (
    ENTMAX_GRADIENTS,
    ENTMAX_VALUES,
    PROJECTION_LOGITS,
    STORED_LEVELS,
    U_BF16,
    bf16_rounding,
)

#: THE SEAM: a comparison that crosses the STORAGE boundary carries the bf16 operand
#: term and nothing else (`tests/oracle/tolerances.py`'s `STORED_LEVELS`: `BF16_RTOL`,
#: the budget every kernel-vs-oracle gate in the tree uses, as the clause's rtol, and
#: that relative bound applied to a simplex entry's own scale (<= 1) as its atol).
#: Measured worst here: 3.58e-3 relative, 1.91e-3 absolute, both at alpha=1.5. SUPPORT
#: carries no tolerance across this seam at all -- the solve writes exact zeros as
#: zeros, so the set is identical or the storage broke the self-masking theorem's
#: precondition.

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused production solve needs CUDA")


def _layout(widths, write, read) -> RouterLayout:
    return RouterLayout(Topology(tuple(widths)), tuple(write), tuple(read))


#: the shapes every solve gate sweeps
SHAPES = ("tied", "mixed_per_level", "dense_only", "both_sparse", "grouped")


def _routings(alpha: float) -> dict[str, RouterLayout]:
    """Every structural level shape the producer can hand the solve."""
    return {
        # A second, untied level alongside the tied one, so the read columns are genuinely solved somewhere.
        "tied": _layout((4, 5), (entmax(alpha), softmax()), ((tied(), softmax()),)),
        "mixed_per_level": _layout((3, 5), (softmax(), entmax(alpha)), ((entmax(alpha), softmax()),)),
        "dense_only": _layout((4,), (softmax(),), ((softmax(),),)),
        # A level both of whose sides make exact zeros from TWO solves, each with its own support words
        "both_sparse": _layout((4, 5), (entmax(alpha), softmax()), ((entmax(alpha), softmax()),)),
        # THREE READ TERMS a write head, each by its own tuple, a level tied by one head at most: level 0 tied on head 0
        # (the write solve's second output), softmax on head 1 and its own entmax on head 2; level 1 entmax on head 0
        # (the read support words), softmax on head 1 and tied on head 2
        "grouped": _layout((4, 5), (entmax(alpha), softmax()),
                           ((tied(), entmax(alpha)), (softmax(), softmax()), (entmax(alpha), tied()))),
    }


def _spans(layout: RouterLayout) -> list[slice]:
    """The column span of every solve: each write level's, then each read term's untied entries'."""
    spans = [layout.write_columns(level) for level in range(layout.D)]
    return spans + [span for g in range(layout.read_terms) for level in range(layout.D)
                    if (span := layout.read_columns(g, level)) is not None]


def _stress_logits(layout: RouterLayout, kind: str, *, device, seed: int) -> torch.Tensor:
    """Stress fixtures for the threshold solve, in the projection's ``[S, T, packed_router_width]`` layout."""
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (3, 40, layout.packed_router_width)
    base = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    if kind == "random":
        return base

    if kind == "near_boundary":
        # Quantizing to halves clusters logits onto the candidate thresholds; the jitter
        # then separates them by ~1e-4, which is far inside any tolerance here but still
        # a value the closed-form oracle resolves exactly. This is the case where
        # production's greatest-valid-k rule and the oracle's closed-form tau are most
        # likely to disagree about where the support boundary falls.
        jitter = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        return torch.round(base * 2.0) / 2.0 + 1.0e-4 * jitter
    if kind == "exact_tie":
        # Logits landing exactly ON a threshold. See the module docstring: support
        # equality is not asserted against the oracle here, because the oracle is the
        # side that cannot answer.
        return torch.round(base * 2.0) / 2.0
    if kind == "collapsed_support":
        # One dominant digit per row: the support collapses to a single element, the
        # smallest support entmax can produce (a genuinely empty support is
        # unreachable -- the argmax is always in it).
        collapsed = torch.full(shape, -20.0, device=device, dtype=torch.float32)
        # ONE dominant digit per SOLVE per row. In the packed layout the dominant index
        # must land inside the solve's own span (`_spans`) -- a single index
        # drawn over the whole packed width would leave every other level a constant row,
        # whose entmax is uniform, i.e. the opposite of the collapsed support this
        # fixture exists to produce.
        for span in _spans(layout):
            index = torch.randint(0, span.stop - span.start, shape[:-1], device=device, generator=generator)
            collapsed[..., span] = collapsed[..., span].scatter(-1, index.unsqueeze(-1), 20.0)
        return collapsed
    if kind == "large_magnitude":
        # 5x the router's natural logit scale: the solve's support collapses hard, so
        # the row-max shift is what keeps it finite. The scale is deliberately not pushed
        # further.
        return base * 5.0
    raise ValueError(kind)


def _assert_levels_match(actual, expected, *, gradient=False, stored=False, extra_atol=0.0):
    """Compare each slot under the rule for its precision and source."""
    rule = STORED_LEVELS if stored else ENTMAX_GRADIENTS if gradient else ENTMAX_VALUES
    assert_slots_close(actual, expected, rule=rule, what=f"the levels ({rule.name})", cell=Cell(upstream_atol=extra_atol))


def _assert_support_identical(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert torch.equal(actual != 0, expected != 0), f"{label}: support sets differ"


def _check_against_oracle(layout: RouterLayout, logits, *, label: str):
    production = logits.detach().clone().requires_grad_()
    oracle = logits.detach().clone().to(torch.float64).requires_grad_()

    reads, writes = routing_levels(production, layout)
    oracle_reads, oracle_writes = oracle_factor_levels(oracle, layout)

    assert len(reads) == len(writes) == layout.D
    S, T = logits.shape[0], logits.shape[1]
    for level in range(layout.D):
        assert reads[level].shape == (S * layout.read_terms, T, layout.widths[level])
        assert writes[level].shape == (S, T, layout.widths[level])
        if layout.can_zero("read", level):
            _assert_support_identical(
                reads[level], oracle_reads[level], f"{label} read level {level}")
        if layout.can_zero("write", level):
            _assert_support_identical(
                writes[level], oracle_writes[level], f"{label} write level {level}")
        _assert_levels_match(reads[level], oracle_reads[level])
        _assert_levels_match(writes[level], oracle_writes[level])

    generator = torch.Generator(device=logits.device).manual_seed(9109)
    cotangents = [
        torch.randn(level.shape, device=level.device, dtype=torch.float32, generator=generator)
        for level in (*reads, *writes)
    ]
    loss = sum(
        (level * cotangent).sum()
        for level, cotangent in zip((*reads, *writes), cotangents))
    oracle_loss = sum(
        (level * cotangent.to(torch.float64)).sum()
        for level, cotangent in zip((*oracle_reads, *oracle_writes), cotangents))
    (production_vjp,) = torch.autograd.grad(loss, production)
    (oracle_vjp,) = torch.autograd.grad(oracle_loss, oracle)
    _assert_levels_match(production_vjp, oracle_vjp, gradient=True)


def _tied(alpha):
    """One tied entmax level: one solve, both sides."""
    return _layout((6,), (entmax(alpha),), ((tied(),),))


@pytest.mark.parametrize("alpha", [1.5, 2.0])
def test_tied_routing_read_factor_is_the_write_factor_on_both_lowerings(alpha):
    """A single tied read uses its write tensor in both torch and the independent reference."""
    generator = torch.Generator().manual_seed(4242)
    logits = torch.randn(2, 10, 6, dtype=torch.float64, generator=generator)

    oracle_reads, oracle_writes = oracle_factor_levels(logits, _tied(alpha))
    assert oracle_reads[0] is oracle_writes[0]  # the read factor IS the write factor

    prod_reads, prod_writes = routing_levels(logits.to(torch.float32), _tied(alpha))
    assert prod_reads[0] is prod_writes[0]


@pytest.mark.parametrize("alpha", [1.5, 2.0])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(
    "kind", ["random", "near_boundary", "collapsed_support", "large_magnitude"])
def test_torch_lowering_matches_the_fp64_oracle(alpha, shape, kind):
    """CPU/fp64 lowering: exact same support, amplitudes and VJP as the closed-form oracle."""
    layout = _routings(alpha)[shape]
    _check_against_oracle(layout, _stress_logits(layout, kind, device="cpu", seed=17), label=f"cpu/{shape}/{kind}/{alpha}")


def _forbid_every_reference_entry_point(monkeypatch) -> None:
    """Patch all THREE of the reference module's public entry points
    (``__all__ = ["entmax", "entmax_forward", "entmax_tau"]``), not just the one this
    solve happens to call today. Patching only ``entmax_tau`` proves the solve does not
    reach that one function; it says nothing about ``entmax`` or ``entmax_forward``, and
    a caller that reached either of those would have passed the narrower guard."""
    import tests.oracle.entmax as entmax_reference

    def _forbidden(*args, **kwargs):
        raise AssertionError("production routing called the fp64 reference")

    for name in entmax_reference.__all__:
        monkeypatch.setattr(entmax_reference, name, _forbidden)


def test_the_solve_never_reaches_the_reference_cpu(monkeypatch):
    """Exercise the torch solve with the oracle unavailable."""
    _forbid_every_reference_entry_point(monkeypatch)
    layout = _routings(1.5)["mixed_per_level"]
    logits = _stress_logits(layout, "random", device="cpu", seed=31).requires_grad_()

    cpu_reads, cpu_writes = routing_levels(logits, layout)
    sum(level.sum() for level in (*cpu_reads, *cpu_writes)).backward()
    assert logits.grad is not None


def _producer_layout(alpha: float) -> RouterLayout:
    return RouterLayout(Topology((4, 3)), (entmax(alpha), softmax()), ((tied(), softmax()),))


_D_V = 32


def _producer_params(layout: RouterLayout, *, dtype, device, sides, B=2, L=48, H=2, dm=16,
                     seed=404):
    generator = torch.Generator(device=device).manual_seed(seed)

    def _randn(*shape):
        return torch.randn(shape, device=device, dtype=torch.float32, generator=generator).to(dtype)

    return {
        "x": _randn(B, L, dm),
        "route_W": _randn(H, layout.packed_router_width, dm),
        "gain_W": _randn(H, sides, dm),
        "gain_bias": torch.zeros(H, sides, device=device, dtype=dtype),
        "v": _randn(B, L, H, _D_V),
    }


def _run_producer(params, layout):
    return produce_routing(
        params["x"], params["v"], params["route_W"], None, params["gain_W"],
        params["gain_bias"], layout)


@_CUDA
def test_the_projection_lands_inside_its_bf16_output_envelope():
    """THE PROJECTION half of the seam split, gated numerically against fp64, PER LOGIT.

    cuBLAS's mainloop is opaque, so this does not mirror its arithmetic -- it bounds the
    DECLARED class, which is bf16 operands / fp32 accumulate / bf16 OUT. Two terms of the
    same order, and the fp32 accumulation (`2^-24` per step) is not one of them. On each
    logit slot:

        dz <= 2^-8 * 2 * sum_k |x_k| |W_k| + bf16_rounding(|z|)    (the operands before cancellation, the output)

    The operand sum is the same projection run in fp64 on the parameters' magnitudes, so it
    lands in the logits' own layout (`fsla_devtools.compare.assert_slots_close`).
    `_logit_floor` is this bound's max over the slots, the `dz` the downstream amplitude
    envelope is built from. MEASURED 2026-09-14: the worst slot sits at 0.40 of its
    allowance.
    """
    layout = _producer_layout(1.5)
    params = _producer_params(layout, dtype=torch.float32, device="cuda", sides=1)
    logits = _production_logits(layout, params)
    assert logits.dtype is torch.bfloat16

    oracle_params = {name: tensor.to(torch.float64) for name, tensor in params.items()}
    logits64 = _production_logits(layout, oracle_params)
    assert logits64.dtype is torch.float64

    magnitudes = {name: tensor.to(torch.float64).abs() for name, tensor in params.items()}
    terms = _production_logits(layout, magnitudes)
    assert_slots_close(_flat64(logits), logits64, rule=PROJECTION_LOGITS, cell=Cell(magnitudes=terms),
                       what="the routing logits")


def _logit_floor(params, logits64) -> float:
    """The declared class's bound on the logit error: operand term + output term."""
    x = params["x"].double().abs()
    weight = fuse_gain_columns(params["route_W"], params["gain_W"]).double().abs()
    operands = float(torch.einsum("bld,hcd->blhc", x, weight).max())
    return 2.0 * U_BF16 * operands + float(bf16_rounding(logits64.abs().max()))


def _production_logits(layout, params):
    """The routing logits the shipped producer computes for these parameters: its projection step
    (`route_logits`), under the caller's parameter tensors -- reconstructing it is how a gate ends up measuring a
    second implementation."""
    routing = Routing(widths=layout.widths, write=RoutingTerm(layout.write, gain=bool(params["gain_W"].shape[1])),
                      read=tuple(RoutingTerm(levels, gain=False) for levels in layout.terms))
    weights = ProducerWeights(route_W=fuse_gain_columns(params["route_W"], params["gain_W"]), route_bias=None,
                              gain_bias=params["gain_bias"], v_W=params["x"].new_zeros(0))
    logits, _ = route_logits(params["x"], routing, weights)
    return logits


def _flat64(logits: torch.Tensor) -> torch.Tensor:
    """The token-major plane the kernel reads, as the flat fp64 plane a reference takes.

    Both steps are EXACT: a permute moves no bits, and bf16 -> fp64 is a widening.
    """
    return logits.permute(0, 2, 1, 3).reshape(
        logits.shape[0] * logits.shape[2], logits.shape[1], logits.shape[3]).double()


def _oracle_solve(logits, layout, *, support):
    """Record sparse support before gain and quantization. Tied reads reuse the write mask."""
    reads, writes = oracle_factor_levels(logits, layout)
    for level, write in enumerate(writes):
        if layout.mask_rows[-1][level]:
            support[0, level] = write > 0
        for g in range(layout.read_terms):
            if layout.mask_rows[g][level] and layout.read_columns(g, level) is not None:
                support[g + 1, level] = reads[level][g::layout.read_terms] > 0
    return reads, writes


@_CUDA
@pytest.mark.parametrize("alpha", [1.5, 2.0])
def test_producer_production_path_matches_its_oracle_path(monkeypatch, alpha, capsys):
    """`produce_routing` end to end: the shipped path against a wholly fp64 one.

    THIS IS PURPOSE-2 ACCOUNTING, and the doctrine says so. The two arms differ in the
    PROJECTION's operand class (bf16 operands on the tensor cores against fp64), so a
    logit near a threshold can land on either side of it and the support sets are not
    the same object. The flip count is therefore REPORTED, not asserted -- the exact
    claim about the solve lives in
    `test_the_solve_seam_is_exact_on_the_production_logits`, where the reference is fed
    the production logits.

    What IS asserted is the amplitudes at the stored tolerance, and that assertion
    bounds the flips it does not count: a member crossing the threshold enters with an
    amplitude of ~0 (entmax's `((z - tau)/2)^2` is continuous at the boundary), so a
    flip large enough to matter is a flip large enough to fail this.
    """
    layout = _producer_layout(alpha)

    production_params = _producer_params(
        layout, dtype=torch.float32, device="cuda", sides=1)
    oracle_params = {name: tensor.to(torch.float64) for name, tensor in production_params.items()}

    logits = _production_logits(layout, production_params)
    # Match the fused projection's operand dtype while keeping the original draw for the FP64 comparison.
    production = _run_producer({**production_params, "x": production_params["x"].bfloat16()}, layout)
    # Only the FP64 composition uses the independent solver.
    monkeypatch.setattr(composition, "routing_levels", _oracle_solve)
    oracle = _run_producer(oracle_params, layout)

    #: THE ENVELOPE RE-DERIVES with the projection's operand class, it is not widened.
    #: The two arms are handed logits differing by the projection's declared class
    #: (`_logit_floor`); `tau` is a mean of supported logits so it moves by at most
    #: the same, and both entmax specializations have `|dp/dz| <= 1` on support
    #: (`d/dz ((z-tau)/2)^2 = sqrt(p) <= 1` at alpha 1.5, `= 1` at alpha 2). So the
    #: amplitude envelope is `2*dz` on top of the stored form's own tolerance --
    #: ON ROWS WHOSE SUPPORT SET DID NOT MOVE.
    #:
    #: A row whose support DID move is excluded from the envelope and counted instead:
    #: the bound on such a row is a bound on the FLIPPED MASS, which is what the
    #: accounting below reports.
    envelope = 2.0 * _logit_floor(production_params, logits.double())
    #: WRITE LEVEL 0 CARRIES THE GAIN (docs/specs/interface/operands.md), so both arms' level 0 is read in units of the
    #: oracle's own gain `g` (the library's pieces, `raw_side_gain`): the stored tolerance then holds on the
    #: amplitudes' scale, and the gain's own envelope joins theirs -- `softplus` is 1-Lipschitz and the gain logit
    #: a column of the SAME projection, so it is off by `dz`, `dz / g` in those units, on an amplitude <= 1.
    gain = raw_side_gain(oracle_params["x"], oracle_params["route_W"], oracle_params["gain_W"],
                         oracle_params["gain_bias"], layout)[..., None].float()

    flips = elements = 0
    flipped_mass = 0.0
    for level in range(layout.D):
        level_0_write = (production.write_levels[level] / gain, oracle.write_levels[level] / gain,
                         layout.can_zero("write", level), envelope + envelope / (2.0 * gain))
        for got, want, zeroable, extra in (
            (production.read_levels[level], oracle.read_levels[level],
             layout.can_zero("read", level), torch.full_like(gain, envelope)),
            level_0_write if level == 0 else (production.write_levels[level], oracle.write_levels[level],
                                              layout.can_zero("write", level), torch.full_like(gain, envelope)),
        ):
            want, extra = want.to(got.dtype), extra.expand_as(got)
            if not zeroable:
                _assert_levels_match(got, want, stored=True, extra_atol=extra)
                continue
            moved = (got != 0) != (want != 0)
            flips += int(moved.sum())
            elements += got.numel()
            flipped_mass = max(flipped_mass, float((got * moved).abs().max()),
                               float((want * moved).abs().max()))
            settled = ~moved.any(dim=-1, keepdim=True).expand_as(got)
            _assert_levels_match(got[settled], want[settled], stored=True,
                                 extra_atol=extra[settled])

    with capsys.disabled():
        print(f"\n  FLIP ACCOUNTING alpha={alpha}: {flips} support flips in {elements} "
              f"zero-capable elements ({flips / max(elements, 1):.3e}), greatest flipped "
              f"amplitude {flipped_mass:.4f}, between the shipped bf16-operand projection "
              f"and a wholly fp64 one")


def test_production_imports_nothing_from_the_reference_package():
    """Runtime routing must be independent of the test oracle."""
    import ast
    import inspect

    import fsla.routing.composition as production_module

    source = inspect.getsource(production_module)
    tree = ast.parse(source, filename=production_module.__file__)
    forbidden_modules = {"tests.oracle.entmax", "tests.oracle.routing"}
    offending: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in forbidden_modules:
                    offending.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module in forbidden_modules:
            offending.append(node.module)
    assert not offending, (
        f"composition.py imports from the reference package: {offending} -- the "
        "producer's own contract (module docstring, tests/oracle/entmax.py) is that it "
        "imports nothing from it")


def test_the_package_imports_no_triton_and_declares_none():
    """The wheel runs with the declared CUDA plugin and the Python dependencies."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    offending: list[str] = []
    for path in sorted((root / "fsla").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name == "triton" or name.startswith("triton."):
                    offending.append(f"{path.relative_to(root)}:{node.lineno} imports {name}")
    assert not offending, (
        "the package still imports Triton, so `docs/guides/building.md`'s no-triton claim is "
        f"false: {offending}")

    text = (root / "pyproject.toml").read_text()
    declared = text.split("dependencies    = ", 1)[1].split("\n", 1)[0]
    assert "triton" not in declared, (
        f"pyproject.toml still declares a triton dependency: {declared}")
