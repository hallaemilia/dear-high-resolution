"""Configuration loading and validation for the public DEAR high-res workflows.

JSON and YAML files are accepted.  Dataset factor order and the SCM edge mask
are deliberately part of the public configuration: neither is inferred from a
checkpoint filename or an experiment roster.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


SUPPORTED_RESOLUTIONS = (64, 96, 128)
SUPPORTED_FACTORS = {
    "pendulum": ("angle", "light", "shadow_length", "shadow_position"),
    "satellite": ("buildings", "roads", "cars"),
}
ARCHITECTURE_ID = "dear-highres-sagan-v2"


def load_config(path):
    """Load one JSON or YAML mapping without applying hidden defaults."""
    config_path = Path(path).expanduser()
    with config_path.open(encoding="utf-8") as handle:
        if config_path.suffix.lower() == ".json":
            values = json.load(handle)
        elif config_path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - dependency error is environment-specific
                raise ImportError(
                    "YAML configuration requires PyYAML; install the package dependencies."
                ) from exc
            values = yaml.safe_load(handle)
        else:
            raise ValueError("Config files must use .json, .yaml, or .yml: {}".format(config_path))
    if not isinstance(values, dict):
        raise ValueError("Config root must be a mapping: {}".format(config_path))
    return values


def _factor_names(value):
    if isinstance(value, str):
        value = [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("factor_names must be a non-empty ordered list")
    names = tuple(str(item).strip() for item in value)
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("factor_names must contain distinct non-empty names")
    return names


def _graph_matrix(value, size):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("graph must be a JSON matrix when supplied on the CLI") from exc
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError("graph must be a {}x{} matrix".format(size, size))
    matrix = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != size:
            raise ValueError("graph must be a {}x{} matrix".format(size, size))
        normalized_row = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("graph entries must be numeric 0/1 edge-mask values")
            number = float(item)
            if not math.isfinite(number) or number not in (0.0, 1.0):
                raise ValueError("graph entries must be exactly 0 or 1")
            normalized_row.append(int(number))
        matrix.append(normalized_row)
    if any(matrix[index][index] for index in range(size)):
        raise ValueError("graph diagonal must be zero")
    _validate_dag(matrix)
    return matrix


def _validate_dag(matrix):
    """Validate a row-source/column-child adjacency mask with Kahn's algorithm."""
    size = len(matrix)
    indegree = [sum(matrix[parent][child] for parent in range(size)) for child in range(size)]
    ready = [index for index, degree in enumerate(indegree) if degree == 0]
    visited = 0
    while ready:
        parent = ready.pop()
        visited += 1
        for child, edge in enumerate(matrix[parent]):
            if edge:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
    if visited != size:
        raise ValueError("graph must be acyclic")


def resolve_scientific_config(args):
    """Validate and canonicalize dataset, factors, graph, and image-domain settings.

    The graph uses DEAR's row-vector convention: ``graph[i][j] == 1`` means
    factor ``i`` is permitted to be a direct parent of factor ``j``.
    """
    dataset = str(getattr(args, "dataset", "")).lower()
    if dataset not in SUPPORTED_FACTORS:
        raise ValueError(
            "dataset must be one of {}; got {!r}".format(tuple(SUPPORTED_FACTORS), dataset)
        )
    image_size = int(getattr(args, "image_size", 0))
    if image_size not in SUPPORTED_RESOLUTIONS:
        raise ValueError(
            "image_size must be one of {}; got {}".format(SUPPORTED_RESOLUTIONS, image_size)
        )
    if getattr(args, "normalize_images", None) is not True:
        raise ValueError(
            "DEAR training requires normalize_images=true: real images and the tanh "
            "generator must both use [-1,1]."
        )
    if getattr(args, "resize_method", "bilinear") != "bilinear":
        raise ValueError("The public resize method must be bilinear")
    if getattr(args, "resize_antialias", True) is not True:
        raise ValueError(
            "resize_antialias=false is unsupported because the Pillow bilinear "
            "preprocessing contract is antialiased"
        )
    if getattr(args, "dec_dist", "implicit") not in ("deterministic", "implicit"):
        raise ValueError(
            "The public decoder must be deterministic or implicit; gaussian decoder samples "
            "are not guaranteed to remain in the tanh image domain."
        )
    if getattr(args, "architecture_id", ARCHITECTURE_ID) != ARCHITECTURE_ID:
        raise ValueError(
            "architecture_id must be {!r}".format(ARCHITECTURE_ID)
        )
    if str(getattr(args, "prior", "")) not in ("linscm", "nlrscm"):
        raise ValueError("The public prior must be linscm or nlrscm")

    factors = _factor_names(getattr(args, "factor_names", None))
    expected = SUPPORTED_FACTORS[dataset]
    if factors != expected:
        raise ValueError(
            "{} factor_names must be exactly {} in that order; got {}".format(
                dataset, list(expected), list(factors)
            )
        )
    latent_dim = int(getattr(args, "latent_dim", 0))
    if latent_dim < len(factors):
        raise ValueError(
            "latent_dim must be at least the number of factors ({}), got {}".format(
                len(factors), latent_dim
            )
        )
    supervision = str(getattr(args, "sup_type", "ce"))
    if dataset == "satellite" and supervision != "ce":
        raise ValueError("Satellite supervision requires sup_type=ce")
    graph_value = getattr(args, "graph", None)
    if "scm" in str(getattr(args, "prior", "")):
        if graph_value in (None, ""):
            raise ValueError("SCM priors require an explicit graph matrix")
        graph = _graph_matrix(graph_value, len(factors))
    else:
        if graph_value not in (None, "", []):
            raise ValueError("A causal graph cannot be configured for a non-SCM prior")
        graph = []

    args.dataset = dataset
    args.image_size = image_size
    args.factor_names = list(factors)
    args.graph = graph
    args.architecture_id = ARCHITECTURE_ID
    return factors, graph


def graph_tensor(graph):
    """Convert a validated graph edge mask to the tensor expected by ``SCM``."""
    import torch

    return torch.tensor(graph, dtype=torch.float32)
