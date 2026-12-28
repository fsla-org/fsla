# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Graph contract tests on synthetic captures. No driver initialization or device."""
import pytest
from cuda.bindings import driver

from tests.integration.graph_edges import STAMP, Edge, Graph, Node, inspect_graph


def kernel(name):
    return Node("KERNEL", name)


def test_repeated_visits_are_ordered_by_edges_and_projection_follows_readout():
    nodes = tuple(kernel(name + "_kernel") for name in ("carry_plan", "carry", "intra", "readout"))
    visits = ("carry_plan", "carry", "intra", "readout") * 2
    graph = Graph(nodes * 2 + (Node("MEMCPY"), kernel("gemm")),
                  (Edge(4, 5, 1, 1), Edge(5, 6, 1, 1), Edge(6, 7), Edge(7, 8), Edge(8, 0),
                   Edge(0, 1, 1, 1), Edge(1, 2, 1, 1), Edge(2, 3), Edge(3, 9)))
    graph.check(visits, timed=False, projected_out=True)
    with pytest.raises(AssertionError, match="no projection"):
        Graph(graph.nodes, graph.edges[:-1]).check(visits, timed=False, projected_out=True)


@pytest.mark.parametrize("edge", [Edge(0, 1), Edge(0, 1, 1, 0), Edge(0, 1, 1, 2), Edge(0, 1, 1, 1, 1)])
def test_only_the_programmatic_port_and_dependency_qualify(edge):
    nodes = (kernel("produce_decode_kernel"), kernel("decode_kernel"))
    with pytest.raises(AssertionError):
        Graph(nodes, (edge,)).check(("produce_decode", "decode"), timed=False)


def test_an_intervening_node_cannot_replace_the_producer():
    nodes = (kernel("produce_decode_kernel"), Node("MEMSET"), kernel("decode_kernel"))
    with pytest.raises(AssertionError, match="missing direct"):
        Graph(nodes, (Edge(0, 1), Edge(1, 2))).check(("produce_decode", "decode"), timed=False)
    with pytest.raises(AssertionError):
        Graph(nodes, (Edge(0, 1), Edge(1, 2, 1, 1))).check(("produce_decode", "decode"), timed=False)


def test_stopwatch_cannot_signal_a_public_decode_or_leave_work_unbounded():
    nodes = (kernel(STAMP), kernel("decode_kernel"), kernel(STAMP))
    Graph(nodes, (Edge(0, 1), Edge(1, 2))).check(("decode",), timed=True)
    with pytest.raises(AssertionError):
        Graph(nodes, (Edge(0, 1, 1, 1), Edge(1, 2))).check(("decode",), timed=True)
    with pytest.raises(AssertionError, match="unbounded"):
        Graph(nodes + (kernel("extra"),), (Edge(0, 1), Edge(1, 2))).check(("decode",), timed=True)


def test_driver_reader_keeps_typed_edges_and_child_graphs(monkeypatch):
    class Retained:
        def raw_cuda_graph(self):
            return 9

    success = driver.CUresult.CUDA_SUCCESS
    kinds = driver.CUgraphNodeType
    handles = {9: (1, 3, 2), 8: (4,)}
    edge = driver.CUgraphEdgeData()
    edge.type = edge.from_port = 1
    params = driver.CUDA_KERNEL_NODE_PARAMS()
    params.func = driver.CUfunction(1)
    monkeypatch.setattr(driver, "cuGraphGetNodes",
                        lambda graph, n=0: (success, handles[int(graph)][:n], len(handles[int(graph)])))
    monkeypatch.setattr(driver, "cuGraphNodeGetType",
                        lambda h: (success, [None, kinds.CU_GRAPH_NODE_TYPE_KERNEL, kinds.CU_GRAPH_NODE_TYPE_KERNEL,
                                             kinds.CU_GRAPH_NODE_TYPE_GRAPH, kinds.CU_GRAPH_NODE_TYPE_MEMSET][h]))
    monkeypatch.setattr(driver, "cuGraphChildGraphNodeGetGraph", lambda h: (success, 8))
    monkeypatch.setattr(driver, "cuGraphKernelNodeGetParams", lambda h: (success, params))
    monkeypatch.setattr(driver, "cuFuncGetName", lambda f: (success, b"test_kernel"))
    monkeypatch.setattr(driver, "cuGraphGetEdges",
                        lambda graph, n=0: (success, [1], [2], [edge], int(int(graph) == 9)))
    graph = inspect_graph(Retained())
    assert graph.nodes[1].child == Graph((Node("MEMSET"),), ())
    assert graph.nodes[0].kernel == "test_kernel"
    assert graph.edges == (Edge(0, 2, 1, 1),)
    monkeypatch.setattr(driver, "cuGraphGetEdges", lambda graph, n=0: (success, [1], [2], 1))
    with pytest.raises(RuntimeError, match="edge metadata unavailable"):
        inspect_graph(Retained())


def test_only_the_full_output_gemm_can_request_an_implicit_grid_exit_trigger():
    nodes = (kernel("produce_decode_kernel"), kernel("decode_kernel"), kernel("nvjet_sm100_gemm"))
    visits = ("produce_decode", "decode")
    for final in (Edge(1, 2), Edge(1, 2, 1, 1)):
        Graph(nodes, (Edge(0, 1, 1, 1), final)).check(visits, timed=False, projected_out=True)
    edges = (Edge(0, 1, 1, 1), Edge(1, 2, 1, 1))
    with pytest.raises(AssertionError):
        Graph(nodes, edges).check(visits, timed=False)
    with pytest.raises(AssertionError):
        Graph((*nodes[:2], kernel(STAMP)), edges).check(visits, timed=False, projected_out=True)
    with pytest.raises(AssertionError):
        Graph(nodes, (edges[0], Edge(1, 2, 1, 0))).check(visits, timed=False, projected_out=True)


def test_prefill_projection_can_follow_direct_readout_at_each_range_boundary():
    nodes = (kernel("readout_kernel"), kernel("nvjet_sm100_gemm"))
    edges = (Edge(0, 1, 1, 1),)
    Graph(nodes, edges).check(("readout",), timed=False, projected_out=True)
    Graph(nodes, (Edge(0, 1),)).check(("readout",), timed=False, projected_out=True)
    Graph(nodes * 2, (*edges, Edge(1, 2), Edge(2, 3, 1, 1))).check(
        ("readout", "readout"), timed=False, projected_out=True)
    with pytest.raises(AssertionError):
        Graph(nodes, edges).check(("readout",), timed=False)
    with pytest.raises(AssertionError):
        Graph(nodes, (Edge(0, 1, 1, 0),)).check(("readout",), timed=False, projected_out=True)
    with pytest.raises(AssertionError):
        Graph((nodes[0], kernel("other")), edges).check(("readout",), timed=False, projected_out=True)
    with pytest.raises(AssertionError):
        Graph((nodes[0], kernel("direct_copy_kernel_cuda"), nodes[1]),
              (Edge(0, 1), Edge(1, 2, 1, 1))).check(("readout",), timed=False, projected_out=True)
