# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE INTERNAL FORMAT: scaled blocks in their storage form, plane-major, and the straight-through view.

A SCALED BLOCK is unit-max rows in a storage FORM and each row's max as its fp32 scale (docs/specs/interface/operands.md): a
routing level's rows on either side -- one type, :class:`ScaledBlock`. A :class:`Form` states the storage type and
whether an entry may be negative, and quantizing into it and dequantizing out of it are written once, on it. The form is
``ROWS`` (u8, the row max at 255, a zero a zero -- every routing level, dense or sparse); the values are raw bf16 and no
block (docs/specs/interface/operands.md). A routing form is nonnegative, because the den, the liveness words and the decay's
shares need it, and :meth:`Form.quantize` refuses an entry its form does not hold. THE ROWS ARE PLANE-MAJOR
(docs/specs/interface/bundle.md). Each token has a contiguous row. Prefill reserves whole 64-token tiles.
Decode reserves one token.
``straight_through`` hands a consumer the DEQUANTIZED values with an identity gradient, which is how the format trains
(docs/specs/interface/bundle.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from fsla.routing.topology import padded_level_width

__all__ = [
    "AMP_LEVELS",
    "ROWS",
    "ROW_ALIGNMENT",
    "ROW_DTYPE",
    "TILE_TOKENS",
    "Form",
    "ScaledBlock",
    "plane_major",
    "refuse_unheld",
    "straight_through",
    "tile_shape",
    "token_major",
]

#: u8 coefficient levels: the row max at 255.
AMP_LEVELS = 255.0
#: the stored coefficient form: u8 at every depth.
ROW_DTYPE = torch.uint8
#: Prefill reserves whole token tiles, independent of the aligned digit width.
TILE_TOKENS = 64
#: Each CUDA routing tensor starts on a 128-byte boundary, including views.
ROW_ALIGNMENT = 128


def tile_shape(B: int, H: int, T: int, width: int, *, decode: bool = False) -> tuple[int, ...]:
    """Physical [batch, planes, stored tokens, digits]. Even one prefill token reserves 64 rows."""
    if decode and T != 1:
        raise ValueError(f"a decode call of the producer is one token a sequence, got {T}")
    tokens = 1 if decode else -(-T // TILE_TOKENS) * TILE_TOKENS
    return B, H, tokens, padded_level_width(width)


def plane_major(rows: torch.Tensor, *, decode: bool = False) -> torch.Tensor:
    """Pack logical [B, T, P, W] rows with zero token and digit tails."""
    B, T, H, W = rows.shape
    shape = tile_shape(B, H, T, W, decode=decode)
    data = rows.transpose(1, 2)
    if shape == data.shape:
        return data.contiguous()
    padded = rows.new_zeros(shape)
    padded[:, :, :T, :W] = data
    return padded


def token_major(data: torch.Tensor, tokens: int, width: int) -> torch.Tensor:
    """Copy just the requested tokens and digits in [B, T, P, W] order for the references."""
    return data[:, :, :tokens, :width].transpose(1, 2).clone(memory_format=torch.contiguous_format)


@dataclass(frozen=True, slots=True)
class Form:
    """A SCALED BLOCK'S STORAGE FORM: the stored type, whether an entry may be negative and the stored value of a row's
    max (``top``)."""

    name: str
    dtype: torch.dtype
    signed: bool
    top: float

    def unheld(self, x: torch.Tensor) -> torch.Tensor:
        """Whether ``x`` has an entry this form does not hold -- a negative one in a nonnegative form, a non-finite one
        in any -- as a 0-dim bool on ``x``'s device, read by no one yet (:func:`refuse_unheld` reads it)."""
        # Widen low-precision inputs for comparison (fp8 lacks lt). A tiny fp64 negative can narrow to -0.
        values = x if x.dtype == torch.float64 else x.float()
        negative = None if self.signed else (values < 0).any()
        nonfinite = ~torch.isfinite(values.float()).all()
        return nonfinite if negative is None else nonfinite | negative

    def quantize(self, x: torch.Tensor, *, checked: bool = False, decode: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """``(rows, scale fp32 [B, T, H])`` of a floating ``[B, T, H, width]``: each row against its own max, rounded
        once to the nearest digit, the rows plane-major (:func:`plane_major`); an all-zero row stays zero. Refuses an
        entry the form does not hold (:func:`refuse_unheld`), unless the caller ``checked`` the block already."""
        if not checked:
            refuse_unheld([(self, x)])
        exact = x.detach().float()
        scale = exact.abs().amax(dim=-1)
        # Only an all-zero row needs a substitute divisor. Keep its stored scale zero.
        unit = exact / scale.masked_fill(scale == 0, 1.0).unsqueeze(-1)
        return plane_major(torch.round(unit * self.top).to(self.dtype), decode=decode), scale

    def dequantize(self, data: torch.Tensor, scale: torch.Tensor, width: int) -> torch.Tensor:
        """The block's values, fp32 ``[B, T, H, width]``: each stored entry over ``top`` times its row's scale
        (plane-major ``[B, H, T]``)."""
        rows = token_major(data, scale.shape[-1], width)
        return rows.float() / self.top * scale.transpose(1, 2).unsqueeze(-1)


def refuse_unheld(blocks) -> None:
    """Refuse the first ``(form, x)`` of ``blocks`` with an entry its form does not hold: ONE host read for them all, so
    a factory over many blocks waits on the device once."""
    blocks = list(blocks)
    flags = [form.unheld(x.detach()) for form, x in blocks]
    if flags and bool(torch.stack([f.to(flags[0].device) for f in flags]).any()):
        form, _ = next(block for block, flag in zip(blocks, flags) if bool(flag))
        raise ValueError(f"the {form.name} form holds {'finite' if form.signed else 'nonnegative, finite'} entries; "
                         "this block has one it does not")


#: a routing level's rows, dense or sparse: u8, the row max at 255, a zero a zero
ROWS = Form("u8 rows", ROW_DTYPE, signed=False, top=AMP_LEVELS)


def straight_through(exact: torch.Tensor, dequantized: torch.Tensor) -> torch.Tensor:
    """The quantized VALUES, fp32, with ``exact``'s gradient: the rounding is stepped through as identity."""
    wide = exact.float()
    return wide + (dequantized.float() - wide).detach()


def _described(t) -> str:
    return f"{getattr(t, 'dtype', type(t).__name__)} {tuple(getattr(t, 'shape', ()))}"


@dataclass(frozen=True, slots=True)
class ScaledBlock:
    """ONE SCALED BLOCK: a routing level-side's ``width``-digit rows, ``data`` u8 PLANE-MAJOR
    and contiguous in [B, P, stored tokens, width] order (docs/specs/interface/bundle.md), ``scale`` fp32
    ``[B, H, T]`` each row's max PLANE-MAJOR (a (sequence, plane)'s scales one contiguous run, the producer's form), and
    ``source`` the floating original ``[B, T, H, width]``, held ONLY when it requires a gradient (the straight-through
    anchor of :meth:`dequantized`), ``None`` otherwise. ``__post_init__`` checks the structure -- dtype, shapes, one
    device, contiguity -- and never a value: :meth:`quantize` is what refuses an entry the form does not hold."""

    data: torch.Tensor
    scale: torch.Tensor
    form: Form
    width: int
    source: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if type(self.form) is not Form:
            raise TypeError(f"ScaledBlock.form is a fsla.routing.quant.Form (ROWS), got {self.form!r}")
        if type(self.width) is not int or self.width < 1:
            raise ValueError(f"ScaledBlock.width is the rows' digits, an int of at least 1, got {self.width!r}")
        if (not isinstance(self.scale, torch.Tensor) or self.scale.dtype is not torch.float32
                or self.scale.ndim != 3):
            raise ValueError(f"ScaledBlock.scale is the rows' maxima, fp32 [B, P, T], got {_described(self.scale)}")
        if not self.scale.is_contiguous():
            raise ValueError("ScaledBlock.scale must be contiguous in [B, P, T] order")
        if self.scale.is_cuda and self.scale.data_ptr() % 16:
            raise ValueError("ScaledBlock.scale requires 16-byte alignment")
        B, H, T = self.scale.shape
        data = self.data
        compact = T == 1 and isinstance(data, torch.Tensor) and data.ndim == 4 and data.shape[2] == 1
        want = tile_shape(B, H, T, self.width, decode=compact)
        if (not isinstance(data, torch.Tensor) or data.dtype is not self.form.dtype or tuple(data.shape) != want
                or not data.is_contiguous()):
            raise ValueError(f"ScaledBlock.data is the {self.form.name} form's contiguous plane-major {self.form.dtype} "
                             f"{want} (docs/specs/interface/bundle.md), "
                             f"got {_described(data)}")
        if data.is_cuda and data.data_ptr() % ROW_ALIGNMENT:
            raise ValueError(f"ScaledBlock.data requires {ROW_ALIGNMENT}-byte alignment")
        if self.source is not None and tuple(self.source.shape) != (B, T, H, self.width):
            raise ValueError(f"ScaledBlock.source is the rows' floating original, {(B, T, H, self.width)}, "
                             f"got {_described(self.source)}")
        for name in ("scale", "source"):
            t = getattr(self, name)
            if t is not None and t.device != data.device:
                raise ValueError(f"ScaledBlock.{name} is on {t.device} but the rows are on {data.device}")

    @classmethod
    def quantize(cls, x: torch.Tensor, form: Form, *, checked: bool = False, decode: bool = False) -> ScaledBlock:
        """A floating ``[B, T, H, width]`` in, its block in ``form`` out (:meth:`Form.quantize`), the original held as
        ``source`` where it requires a gradient. ``checked`` as :meth:`Form.quantize` takes it."""
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or not x.dtype.is_floating_point:
            raise ValueError(f"a scaled block quantizes a floating [B, T, H, width] tensor, got {_described(x)}")
        data, scale = form.quantize(x, checked=checked, decode=decode)
        source = x if torch.is_grad_enabled() and x.requires_grad else None
        return cls(data=data, scale=scale.transpose(1, 2).contiguous(), form=form, width=x.shape[-1], source=source)

    def rows(self) -> torch.Tensor:
        """The rows token-major, ``[B, T, H, width]`` in the form's type: a copy, for the references."""
        return token_major(self.data, self.tokens, self.width)

    def dequantized(self) -> torch.Tensor:
        """The block as fp32 ``[B, T, H, width]``, ``data / top x scale``, computed at the call; with a ``source`` the
        original's gradient steps straight through the rounding. A consumer still computing on floats calls this at its
        seam."""
        exact = self.form.dequantize(self.data, self.scale, self.width)
        return exact if self.source is None else straight_through(self.source, exact)

    @property
    def batch(self) -> int:
        return self.data.shape[0]

    @property
    def tokens(self) -> int:
        return self.scale.shape[2]

    @property
    def planes(self) -> int:
        return self.data.shape[1]

    @property
    def device(self) -> torch.device:
        return self.data.device

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor the block holds, for the gradient-reachability predicate."""
        return tuple(t for t in (self.data, self.scale, self.source) if t is not None)
