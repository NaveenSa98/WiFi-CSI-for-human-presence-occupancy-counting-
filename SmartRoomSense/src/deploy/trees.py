"""Flatten the trained tree models into plain arrays that a small C function can walk.

Two model kinds are supported, exactly the two the project trains:

- ``lgbm_binary``: a LightGBM binary classifier. p_occupied = sigmoid(scale * sum of one leaf per tree).
- ``rf_mean``: a scikit-learn random forest classifier. class probabilities = mean over trees of the
  leaf's class fractions.

Every tree of one model is stored in the same node table (``FlatForest``). A node is either
a split (``feature >= 0``: go to ``left`` if x[feature] <= threshold, else to ``right``) or a leaf
(``feature == LEAF``: ``left`` is the row of ``leaf_values`` that holds its output).

Precision. The board compares 32-bit floats. Each threshold is stored as the largest float32 that is
<= the original float64 threshold. For any float32 feature value x there is then no float32 strictly
between the two, so ``x <= threshold_f32`` gives exactly the same answer as ``x <= threshold_f64``.
scikit-learn itself casts the features to float32 before comparing, so the forest matches it bit for
bit on any input; LightGBM matches whenever the features are float32 values (which they are on the board).

Anything these two walkers cannot reproduce (categorical splits, missing-value rules, multiclass
boosting, early-stopped boosters, multi-output forests) is refused with ``UnsupportedModelError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

LEAF = -1                       # value of ``feature`` for a leaf node
Kind = Literal["lgbm_binary", "rf_mean"]


class UnsupportedModelError(ValueError):
    """The model uses something the flat tree format (and the C walker) does not reproduce."""


@dataclass(frozen=True)
class FlatForest:
    """All trees of one model in flat arrays (the same layout the C code gets).

    kind:          "lgbm_binary" or "rf_mean" (see module docstring).
    feature_names: model input order; ``feature`` indexes into it.
    classes:       class labels, in the order of the probability columns.
    roots:         (n_trees,) node index of each tree's root.
    feature:       (n_nodes,) feature index of a split, LEAF for a leaf.
    threshold:     (n_nodes,) float32 split threshold (0 for leaves).
    left, right:   (n_nodes,) child node indices of a split; a leaf's ``left`` is its row in leaf_values.
    leaf_values:   (n_leaves, n_outputs) float32: one raw score (LightGBM) or class fractions (forest).
    sigmoid_scale: LightGBM ``sigmoid:`` parameter (1.0 for the plain binary objective; unused by forests).
    """

    kind: Kind
    feature_names: tuple[str, ...]
    classes: tuple[int, ...]
    roots: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf_values: np.ndarray
    sigmoid_scale: float = 1.0

    @property
    def n_trees(self) -> int:
        """Number of trees."""
        return int(self.roots.size)

    @property
    def n_nodes(self) -> int:
        """Number of nodes (splits + leaves) over all trees."""
        return int(self.feature.size)

    @property
    def n_outputs(self) -> int:
        """Values per leaf: 1 for LightGBM, the number of classes for a forest."""
        return int(self.leaf_values.shape[1])

    def check(self) -> None:
        """Raise UnsupportedModelError unless the arrays pass the same checks as C ``sr_forest_check``.

        In particular every child index is larger than its parent's, so every walk terminates.
        """
        n_nodes, n_leaves = self.n_nodes, int(self.leaf_values.shape[0])
        if self.kind not in ("lgbm_binary", "rf_mean"):
            raise UnsupportedModelError(f"unknown model kind {self.kind!r}")
        if not (self.feature.shape == self.threshold.shape == self.left.shape == self.right.shape == (n_nodes,)):
            raise UnsupportedModelError("node arrays have different lengths")
        expected_outputs = 1 if self.kind == "lgbm_binary" else len(self.classes)
        if self.n_outputs != expected_outputs or (self.kind == "rf_mean" and not 2 <= self.n_outputs <= 8):
            raise UnsupportedModelError(f"{self.kind} model has {self.n_outputs} outputs per leaf")
        if self.n_trees == 0 or n_nodes == 0 or not ((self.roots >= 0) & (self.roots < n_nodes)).all():
            raise UnsupportedModelError("tree roots out of range")
        index = np.arange(n_nodes)
        leaf = self.feature == LEAF
        if not ((self.left[leaf] >= 0) & (self.left[leaf] < n_leaves)).all():
            raise UnsupportedModelError("leaf row out of range")
        split = ~leaf
        ok = ((self.feature[split] >= 0) & (self.feature[split] < len(self.feature_names))
              & (self.left[split] > index[split]) & (self.left[split] < n_nodes)
              & (self.right[split] > index[split]) & (self.right[split] < n_nodes)
              & np.isfinite(self.threshold[split]))
        if not ok.all():
            raise UnsupportedModelError("split node with a bad feature, threshold or child index")
        if not np.isfinite(self.leaf_values).all():
            raise UnsupportedModelError("leaf values must be finite")
        if not (math.isfinite(self.sigmoid_scale) and self.sigmoid_scale > 0):
            raise UnsupportedModelError("sigmoid scale must be positive")

    def leaf_rows(self, x: np.ndarray) -> np.ndarray:
        """(n_rows, n_features) features -> (n_rows, n_trees) leaf_values row reached in each tree.

        Walks every tree with float32 comparisons, exactly as the C code does.
        """
        x32 = self._as_float32(x)
        rows = np.arange(x32.shape[0])
        out = np.empty((x32.shape[0], self.n_trees), dtype=np.int64)
        for t, root in enumerate(self.roots):
            node = np.full(x32.shape[0], root, dtype=np.int64)
            while True:
                feat = self.feature[node]
                split = feat >= 0
                if not split.any():
                    break
                n, f = node[split], feat[split]
                go_left = x32[rows[split], f] <= self.threshold[n]
                node[split] = np.where(go_left, self.left[n], self.right[n])
            out[:, t] = self.left[node]
        return out

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(n_rows, n_features) features -> (n_rows, n_classes) probabilities, like ``predict_proba``.

        Leaf values are summed in float64 (the C code does the same).
        """
        values = self.leaf_values[self.leaf_rows(x)].astype(np.float64)    # (rows, trees, outputs)
        if self.kind == "lgbm_binary":
            raw = values[:, :, 0].sum(axis=1)
            p = 1.0 / (1.0 + np.exp(-self.sigmoid_scale * raw))
            return np.column_stack([1.0 - p, p])
        return values.mean(axis=1)

    def _as_float32(self, x: np.ndarray) -> np.ndarray:
        """Check the feature matrix and cast it to float32 (the board's feature type)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"expected (n_rows, {len(self.feature_names)}) features, got shape {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("features contain NaN or infinite values")
        with np.errstate(over="ignore"):
            x32 = x.astype(np.float32)
        if not np.isfinite(x32).all():
            raise ValueError("features overflow float32")
        return x32


def threshold_f32(t: float) -> np.float32:
    """Largest float32 <= t, so ``x <= result`` equals ``x <= t`` for every float32 x."""
    if math.isnan(t):
        raise UnsupportedModelError("split threshold is NaN")
    with np.errstate(over="ignore"):
        t32 = np.float32(t)
    if float(t32) > t:                                   # rounded up (or overflowed to +inf): step down
        t32 = np.nextafter(t32, np.float32(-np.inf), dtype=np.float32)
    return t32


class _Builder:
    """Collects nodes and leaves of several trees into one flat table."""

    def __init__(self) -> None:
        self.feature: list[int] = []
        self.threshold: list[np.float32] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.leaves: list[np.ndarray] = []

    def add_leaf(self, value: np.ndarray) -> int:
        """Append a leaf with this output; return its node index."""
        self.leaves.append(np.asarray(value, dtype=np.float64))
        return self._add(LEAF, np.float32(0.0), len(self.leaves) - 1, 0)

    def add_split(self, feature: int, threshold: float) -> int:
        """Append a split whose children are filled in later by ``set_children``; return its index."""
        return self._add(feature, threshold_f32(threshold), -1, -1)

    def set_children(self, node: int, left: int, right: int) -> None:
        """Point a split at its two child nodes."""
        self.left[node], self.right[node] = left, right

    def _add(self, feature: int, threshold: np.float32, left: int, right: int) -> int:
        self.feature.append(feature)
        self.threshold.append(threshold)
        self.left.append(left)
        self.right.append(right)
        return len(self.feature) - 1

    def arrays(self) -> dict[str, np.ndarray]:
        """The finished node and leaf arrays."""
        leaf_values = np.vstack(self.leaves).astype(np.float32)
        if not np.isfinite(leaf_values).all():
            raise UnsupportedModelError("a leaf value is NaN, infinite or too large for float32")
        return {
            "feature": np.asarray(self.feature, dtype=np.int32),
            "threshold": np.asarray(self.threshold, dtype=np.float32),
            "left": np.asarray(self.left, dtype=np.int32),
            "right": np.asarray(self.right, dtype=np.int32),
            "leaf_values": leaf_values,
        }


def _sigmoid_scale(objective: str) -> float:
    """``"binary sigmoid:1"`` -> 1.0; anything other than a binary objective is refused."""
    parts = objective.split()
    if not parts or parts[0] != "binary":
        raise UnsupportedModelError(f"LightGBM objective must be binary, got {objective!r}")
    scales = [p.split(":", 1)[1] for p in parts[1:] if p.startswith("sigmoid:")]
    scale = float(scales[0]) if scales else 1.0
    if not (math.isfinite(scale) and scale > 0):
        raise UnsupportedModelError(f"bad LightGBM sigmoid scale in {objective!r}")
    return scale


def _add_lgbm_node(b: _Builder, node: dict[str, Any], n_features: int) -> int:
    """Recursively add one LightGBM dump node (and its subtree); return its index."""
    if "leaf_value" in node:
        return b.add_leaf(np.array([node["leaf_value"]]))
    if node.get("decision_type") != "<=":
        raise UnsupportedModelError(f"LightGBM split type {node.get('decision_type')!r} (only '<=')")
    if node.get("missing_type") != "None":
        raise UnsupportedModelError(f"LightGBM missing-value rule {node.get('missing_type')!r} (only 'None')")
    feature = int(node["split_feature"])
    if not 0 <= feature < n_features:
        raise UnsupportedModelError(f"LightGBM split on feature {feature} of {n_features}")
    index = b.add_split(feature, float(node["threshold"]))
    left = _add_lgbm_node(b, node["left_child"], n_features)
    right = _add_lgbm_node(b, node["right_child"], n_features)
    b.set_children(index, left, right)
    return index


def flatten_lgbm(model: Any) -> FlatForest:
    """Fitted ``lightgbm.LGBMClassifier`` (binary) -> FlatForest of kind "lgbm_binary"."""
    dump = model.booster_.dump_model()
    if dump.get("num_class") != 1 or dump.get("num_tree_per_iteration") != 1:
        raise UnsupportedModelError("only binary LightGBM models (one tree per iteration) are supported")
    if dump.get("average_output"):
        raise UnsupportedModelError("LightGBM random-forest mode (average_output) is not supported")
    trees = dump["tree_info"]
    best = getattr(model, "best_iteration_", None)
    if best and best != len(trees):
        raise UnsupportedModelError(f"early-stopped booster: best iteration {best} of {len(trees)} trees")
    if [int(c) for c in model.classes_] != [0, 1]:
        raise UnsupportedModelError(f"LightGBM classes must be [0, 1], got {list(model.classes_)}")

    names = tuple(str(n) for n in dump["feature_names"])
    b = _Builder()
    roots = []
    for tree in trees:
        if tree.get("num_cat", 0):
            raise UnsupportedModelError("categorical LightGBM splits are not supported")
        roots.append(_add_lgbm_node(b, tree["tree_structure"], len(names)))
    return FlatForest(kind="lgbm_binary", feature_names=names, classes=(0, 1),
                      roots=np.asarray(roots, dtype=np.int32),
                      sigmoid_scale=_sigmoid_scale(str(dump["objective"])), **b.arrays())


def flatten_forest(model: Any) -> FlatForest:
    """Fitted ``sklearn.ensemble.RandomForestClassifier`` (single output) -> FlatForest of kind "rf_mean"."""
    if getattr(model, "n_outputs_", 1) != 1:
        raise UnsupportedModelError("multi-output random forests are not supported")
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise UnsupportedModelError("the forest was not trained on named features")
    n_features = len(names)
    b = _Builder()
    roots = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        # Each tree's predict_proba normalises the leaf's class values to sum to 1; do the same here.
        value = tree.value[:, 0, :].astype(np.float64)
        total = value.sum(axis=1, keepdims=True)
        value = value / np.where(total == 0.0, 1.0, total)
        index_of: dict[int, int] = {}
        for i in range(tree.node_count):                 # pass 1: add every node; pass 2 links children
            if tree.children_left[i] == -1:              # sklearn's TREE_LEAF
                index_of[i] = b.add_leaf(value[i])
            else:
                if not 0 <= tree.feature[i] < n_features:
                    raise UnsupportedModelError(f"forest split on feature {tree.feature[i]} of {n_features}")
                index_of[i] = b.add_split(int(tree.feature[i]), float(tree.threshold[i]))
        for i in range(tree.node_count):
            if tree.children_left[i] != -1:
                b.set_children(index_of[i], index_of[int(tree.children_left[i])],
                               index_of[int(tree.children_right[i])])
        roots.append(index_of[0])
    return FlatForest(kind="rf_mean", feature_names=tuple(str(n) for n in names),
                      classes=tuple(int(c) for c in model.classes_),
                      roots=np.asarray(roots, dtype=np.int32), **b.arrays())
