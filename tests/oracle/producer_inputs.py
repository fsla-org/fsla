# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Biased routing fixtures for the two producer contracts."""
import torch


def biased_layer(widths, write, read, *, hidden, heads, d_v, seed):
    """A layer of the declared routing with drawn biases, and its routing."""
    import fsla

    routing = fsla.Routing(topology=widths, write=fsla.RoutingTerm(write),
                           read=tuple(fsla.RoutingTerm(term) for term in read), bias=True)
    torch.manual_seed(seed)
    layer = fsla.FSLA(routing, hidden_size=hidden, num_heads=heads, d_v=d_v).cuda().eval()
    with torch.no_grad():
        layer.route_bias.normal_(std=0.5)
        layer.gain_bias.normal_(std=0.5)
    return layer, routing
