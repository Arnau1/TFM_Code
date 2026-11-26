import sys
from types import ModuleType, SimpleNamespace as NS
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

# To execute the tests, do: pytest -q automatic_tests.py
# All tests pass
# The script imports ALEPH at top level; stub it so tests don't need it.
sys.modules.setdefault("aleph_classes_graph", ModuleType("aleph_classes_graph")).AlephPDB = None

import graph_to_pytorch as ta
from retrieval_metrics import embed_graphs, family_sensitivity
from torch_geometric.loader import DataLoader

'''
PIPELINE TESTS
'''
def random_graph(n=5, node_dim=4, edge_dim=6, family="a"):
    edge_index = torch.randint(0, n, (2, 2 * n))
    return Data(x=torch.randn(n, node_dim), edge_index=edge_index,
                edge_attr=torch.randn(edge_index.size(1), edge_dim), family=family)


def test_read_selection(tmp_path):
    path = tmp_path / "sel.txt"
    path.write_text("d1 a.1\n\nd2 b.2\n")
    assert ta.read_selection(path) == [("d1", "a.1"), ("d2", "b.2")]
    path.write_text("d1 a.1\nd1 b.2\n")
    with pytest.raises(ValueError):
        ta.read_selection(path)


def test_build_graph_sse():
    vec = lambda *v: np.array(v, dtype=float)
    edge = NS(dist=1.0, angle1=0.1, angle2=0.2, min_distance=3.0, max_distance=5.0, weight=1.0)
    far = NS(dist=1.0, angle1=0.1, angle2=0.2, min_distance=20.0, max_distance=25.0, weight=1.0)
    annotation = NS(
        raw_cvs=[(0, None, vec(1, 0, 0), vec(0, 0, 0)), (1, None, vec(0, 2, 0), vec(0, 0, 0))],
        get_sse_fragments=lambda: [NS(fragid=10, cvids=[0], vecLength=[1.5], cvls=[1.0]),
                                   NS(fragid=11, cvids=[1], vecLength=[2.5], cvls=[2.0]),
                                   NS(fragid=12, cvids=[], vecLength=[0], cvls=[])],
        distances_between_fragments={10: {11: edge, 12: edge}, 11: {10: far}},
    )
    graph = ta.build_graph_sse(annotation, dist_threshold=10.0, n_features=4)
    assert graph.x.shape == (2, 4)  # empty fragment dropped
    assert torch.allclose(graph.x[1], torch.tensor([2.0, 2.5, 2.0, 2.0]))
    assert graph.edge_index.tolist() == [[0], [1]]  # far edge and dropped node excluded
    assert graph.edge_attr.shape == (1, 6)


def test_build_graph_cv():
    edge = NS(dist=4.0, angle1=0.1, angle2=0.2, weight=1.0, fragment_count=2)
    annotation = NS(
        get_cvs=lambda include_coil: [NS(cvid=0), NS(cvid=1)],
        raw_cvs=[(0, 3.0), (1, 7.0)],
        distances_between_cv_dict={0: {1: edge}, 1: {0: edge}},
    )
    graph = ta.build_graph_cv(annotation)
    assert graph.x.flatten().tolist() == [3.0, 7.0]
    assert graph.edge_index.shape == (2, 2) and graph.edge_attr.shape == (2, 5)


def test_augment_keeps_edges_consistent():
    graph = random_graph(n=20)
    aug = ta.augment(graph, edge_drop_p=0.5, feat_mask_p=0.5)
    assert aug.edge_index.size(1) == aug.edge_attr.size(0)
    assert aug.x.shape == graph.x.shape
    assert graph.edge_index.size(1) == 40  # original untouched


def test_feature_scaling_standardizes_training_data():
    graphs = [random_graph() for _ in range(10)]
    for g in graphs:
        g.x = g.x * 5 + 3
    stats = ta.fit_feature_scaling(graphs)
    scaled = [ta.scale_graph(g, stats) for g in graphs]
    x = torch.cat([g.x for g in scaled])
    assert torch.allclose(x.mean(0), torch.zeros(4), atol=1e-5)
    assert torch.allclose(x.std(0, unbiased=False), torch.ones(4), atol=1e-5)
    assert graphs[0].x.mean() > 1  # originals not modified


def test_family_batch_sampler():
    dataset = NS(families=["a", "b", "c"], graph_by_fam={"a": [0, 1, 2], "b": [3], "c": [4, 5]})
    sampler = ta.FamilyBatchSampler(dataset, num_per_family=2, other_families=1)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 3
    for batch in batches:
        assert len(batch) == 4
    # Family "b" has one graph: the original plus one augmented copy.
    batch_b = next(b for b in batches if (3, False) in b)
    assert (3, True) in batch_b
    with pytest.raises(ValueError):
        ta.FamilyBatchSampler(dataset, 2, other_families=3)


@pytest.mark.parametrize("model_cls", [ta.AlephModel, ta.DiceyAlephModel])
@pytest.mark.parametrize("operator", ["gine", "gatv2", "pna"])
def test_models_output_normalized_embeddings(model_cls, operator):
    batch = Batch.from_data_list([random_graph() for _ in range(3)])
    deg = torch.tensor([0, 2, 3, 2]) if operator == "pna" else None
    model = model_cls(node_dim=4, edge_dim=6, hidden_dim=32, embedding_dim=16,
                      heads_dim=16, operator=operator, deg=deg)
    z = model(batch)
    assert z.shape == (3, 16)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)


def test_contrastive_loss():
    loss_fn = ta.SupervisedContrastiveLoss()
    good = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    bad = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    families = ["a", "a", "b", "b"]
    assert loss_fn(good, families) < loss_fn(bad, families)
    assert loss_fn(good, ["a", "b", "c", "d"]) == 0  # no positives


def test_update_ema():
    model, ema = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        ema.weight.fill_(0.0)
    ta.update_ema(ema, model, decay=0.9)
    assert torch.allclose(ema.weight, torch.full((2, 2), 0.1))


'''
RETRIEVAL METRICS TESTS
'''

def unit(*v):
    return torch.nn.functional.normalize(torch.tensor(v, dtype=torch.float32), dim=-1)


def test_family_sensitivity_perfect_separation():
    z = torch.stack([unit(1, 0), unit(1, 0.01), unit(0, 1), unit(0.01, 1)])
    rows = [("q1", "a.1.1.1"), ("q2", "a.1.1.1"), ("q3", "b.2.1.1"), ("q4", "b.2.1.1")]
    assert family_sensitivity(z, rows, {"q1", "q2", "q3", "q4"}) == 1.0


def test_family_sensitivity_stops_at_different_fold():
    # The different-fold hit (b.2) is closer than q1's second family member.
    z = torch.stack([unit(1, 0), unit(0, 1), unit(1, 0.2)])
    rows = [("q1", "a.1.1.1"), ("q2", "a.1.1.1"), ("x", "b.2.1.1")]
    assert family_sensitivity(z, rows, {"q1"}) == 0.5


def test_family_sensitivity_same_fold_does_not_stop():
    # Another family of the same fold (a.1) sits in between, but doesn't stop the search.
    z = torch.stack([unit(1, 0), unit(0.5, 1), unit(1, 0.2), unit(0, 1)])
    rows = [("q1", "a.1.1.1"), ("q2", "a.1.1.1"), ("y", "a.1.2.1"), ("x", "b.2.1.1")]
    assert family_sensitivity(z, rows, {"q1"}) == 1.0


def test_family_sensitivity_only_uses_queries():
    z = torch.stack([unit(1, 0), unit(0, 1), unit(1, 0.2), unit(1, 0.1)])
    rows = [("q1", "a.1.1.1"), ("q2", "a.1.1.1"), ("x", "b.2.1.1"), ("x2", "b.2.1.1")]
    assert family_sensitivity(z, rows, {"q1"}) == 0.5
    assert family_sensitivity(z, rows, {"x"}) == 1.0


def test_embed_graphs_keeps_order_and_rows():
    graphs = [random_graph(family=f"f{i}") for i in range(5)]
    for i, g in enumerate(graphs):
        g.name = f"g{i}"
    model = ta.AlephModel(node_dim=4, edge_dim=6, hidden_dim=32, embedding_dim=8)
    model.train()
    z, rows = embed_graphs(model, DataLoader(graphs, batch_size=2), "cpu")
    assert rows == [(f"g{i}", f"f{i}") for i in range(5)]
    assert z.shape == (5, 8) and not model.training
    assert torch.allclose(z[3], model(graphs[3]).squeeze(0), atol=1e-5)