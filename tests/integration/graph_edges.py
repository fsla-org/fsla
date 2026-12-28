# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Read a retained CUDA graph before its owner releases it. Node ids are local to each graph."""
from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter

from cuda.bindings import driver
from fsla_devtools.timing.sm_clock import KERNEL as STAMP

_PDL = (int(driver.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC),
        driver.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC, driver.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT)
_ORDINARY = (0, 0, 0)
_FAMILIES = ("produce_decode", "produce_prefill", "decode", "carry_plan", "carry", "intra", "readout")
_EARLY = {("produce_decode", "decode"), ("carry_plan", "carry"), ("carry", "intra")}


@dataclass(frozen=True)
class Node:
    kind: str
    kernel: str = ""
    child: Graph | None = None

    @property
    def family(self) -> str:
        return next((f for f in _FAMILIES if f"{f}_kernel" in self.kernel), "")


@dataclass(frozen=True)
class Edge:
    source: int
    destination: int
    dependency: int = 0
    from_port: int = 0
    to_port: int = 0


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]

    def order(self) -> tuple[int, ...]:
        """CUDA returns handles in unspecified order. Keep repeated kernel visits distinct."""
        parents = {i: [] for i in range(len(self.nodes))}
        for edge in self.edges:
            parents[edge.destination].append(edge.source)
        return tuple(TopologicalSorter(parents).static_order())

    def check(self, visits: tuple[str, ...], *, timed: bool, projected_out: bool = False) -> None:
        """Require every intended early edge directly and reject any other weak ordering."""
        order = self.order()
        for node in self.nodes:
            if node.child is not None:
                # A child graph is a separate dependency domain. An internal edge cannot satisfy a parent edge.
                node.child.check((), timed=False)
        actual = [i for i in order if self.nodes[i].family]
        names = tuple(self.nodes[i].family for i in actual)
        assert names == visits, (names, visits)
        early = {(a, b) for a, b in zip(actual, actual[1:], strict=False)
                 if (self.nodes[a].family, self.nodes[b].family) in _EARLY}
        # The output GEMM may request PDL from decode or from the ATen copy that
        # assembles a completed prefill range. Both trigger only at grid exit.
        projection_sources = set()
        if projected_out:
            if names[-1:] == ("decode",):
                projection_sources.add(actual[-1])
            for edge in self.edges:
                if (self.nodes[edge.source].family == "readout"
                        and "direct_copy_kernel_cuda" in self.nodes[edge.destination].kernel):
                    projection_sources.add(edge.destination)
        parents = {i: set() for i in order}
        for edge in self.edges:
            pair = edge.source, edge.destination
            ports = edge.dependency, edge.from_port, edge.to_port
            projection = (edge.source in projection_sources
                          and self.nodes[edge.destination].kernel.startswith("nvjet_"))
            expected = _PDL if pair in early or (projection and ports != _ORDINARY) else _ORDINARY
            assert ports == expected, (edge, expected)
            early.discard(pair)
            parents[edge.destination].add(edge.source)
        assert not early, f"missing direct programmatic edges {sorted(early)}"

        ancestors = {}
        for i in order:
            ancestors[i] = parents[i].union(*(ancestors[p] for p in parents[i]))
        for a, b in zip(actual, actual[1:], strict=False):
            assert a in ancestors[b], f"unordered launches {a} and {b}"
        stamps = [i for i in order if self.nodes[i].kernel == STAMP]
        assert len(stamps) == (2 if timed else 0), stamps
        if timed:
            start, end = stamps
            work = set(order) - set(stamps)
            assert work and all(start in ancestors[i] and i in ancestors[end] for i in work), "unbounded stopwatch"
        if projected_out:
            assert any(self.nodes[i].kind == "KERNEL" and i not in stamps and actual[-1] in ancestors[i]
                       for i in order), "no projection after the attention result"


def _read(fn, *args):
    status, *data = fn(*args)
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot inspect captured graph with {fn.__name__}: {status}")
    return data


def _node(handle) -> Node:
    kind, = _read(driver.cuGraphNodeGetType, handle)
    label = kind.name.removeprefix("CU_GRAPH_NODE_TYPE_")
    if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
        params, = _read(driver.cuGraphKernelNodeGetParams, handle)
        if int(params.func):
            name, = _read(driver.cuFuncGetName, params.func)
        else:
            name, = _read(driver.cuKernelGetName, params.kern)
        return Node(label, name.decode())
    if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH:
        child, = _read(driver.cuGraphChildGraphNodeGetGraph, handle)
        return Node(label, child=_inspect(child))
    return Node(label)


def _inspect(handle) -> Graph:
    _, n = _read(driver.cuGraphGetNodes, handle)
    nodes, _ = _read(driver.cuGraphGetNodes, handle, n)
    ids = {int(h): i for i, h in enumerate(nodes)}
    count = _read(driver.cuGraphGetEdges, handle)[-1]
    edges = []
    if count:
        result = _read(driver.cuGraphGetEdges, handle, count)
        if len(result) != 4 or result[2] is None or len(result[2]) != count:
            raise RuntimeError("CUDA graph edge metadata unavailable")
        sources, destinations, data, _ = result
        for a, b, info in zip(sources, destinations, data, strict=True):
            edges.append(Edge(ids[int(a)], ids[int(b)], info.type, info.from_port, info.to_port))
    return Graph(tuple(map(_node, nodes)), tuple(edges))


def inspect_graph(graph) -> Graph:
    """The caller owns a torch CUDAGraph with keep_graph=True throughout the read."""
    return _inspect(driver.CUgraph(graph.raw_cuda_graph()))


def driver_version() -> int:
    version, = _read(driver.cuDriverGetVersion)
    return version
