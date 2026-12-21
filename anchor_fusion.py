"""Eleven fixed equal-weight subsets of four raw Student snapshots."""

from itertools import combinations
import numpy as np

ANCHOR_COUNT = 4
SEARCH = {
    "method": "UniformSubsetEnumeration",
    "anchor_count": ANCHOR_COUNT,
    "candidates": 11,
    "single_candidates": 0,
    "pair_candidates": 6,
    "triple_candidates": 4,
    "quadruple_candidates": 1,
    "equal_weights": True,
    "backward": False,
    "scope": "all subsets of size two, three and four, including old-only subsets",
}


def equal_weight_subsets():
    points = []
    for count in (2, 3, 4):
        for indices in combinations(range(ANCHOR_COUNT), count):
            points.append([1.0 / count if i in indices else 0.0 for i in range(ANCHOR_COUNT)])
    return sorted(points)


def fuse_anchors(anchors, names, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if (
        len(anchors) != ANCHOR_COUNT
        or weights.shape != (ANCHOR_COUNT,)
        or not np.isfinite(weights).all()
        or weights.min() < 0
        or not np.isclose(weights.sum(), 1.0, atol=1e-12)
    ):
        raise RuntimeError("Four complete parameter states and feasible weights are required")
    indices = np.flatnonzero(weights > 0).tolist()
    if len(indices) not in (2, 3, 4) or not np.allclose(
        weights[indices], 1.0 / len(indices), atol=1e-12
    ):
        raise RuntimeError("Only equal-weight two/three/four-model targets are allowed")
    state = {}
    for name in names:
        # Fuse frozen and trainable parameters alike; never alter any raw snapshot.
        value = anchors[indices[0]]["state"][name].double().clone()
        for index in indices[1:]:
            value.add_(anchors[index]["state"][name].double())
        value.div_(len(indices))
        state[name] = value.to(anchors[0]["state"][name].dtype)
    return state


def enumerate_fusions(score):
    trace = []
    for weights in equal_weight_subsets():
        loss, kind = score(weights)
        if not np.isfinite(loss):
            raise RuntimeError("Non-finite uniform-fusion CE")
        trace.append({"weights": weights, "loss_a": float(loss), "evaluation": kind})
    winner = min(
        trace, key=lambda t: (t["loss_a"], sum(w > 0 for w in t["weights"]), tuple(t["weights"]))
    )
    return {
        "weights": winner["weights"],
        "loss_a": winner["loss_a"],
        "search": dict(SEARCH),
        "evaluations": len(trace),
        "fresh_forward_evaluations": sum(t["evaluation"] == "fresh_forward" for t in trace),
        "trace": trace,
        "termination": {"success": True, "message": "All 11 fixed uniform subsets evaluated"},
        "all_subsets_evaluated": True,
        "global_continuous_optimum_claimed": False,
    }
