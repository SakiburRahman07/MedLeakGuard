# SPDX-License-Identifier: Apache-2.0
"""Typed evidence graph construction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from medleakguard.config import AuditConfig
from medleakguard.verification import VerificationResult

ENTITY_NODE_COLUMNS = {
    "patient_id": "patient",
    "lesion_id": "lesion",
    "exam_id": "exam",
    "study_id": "study",
    "series_id": "series",
    "institution_id": "institution",
    "device_id": "device",
    "dataset_id": "source_dataset",
    "source_version": "version",
}
ENTITY_EDGE_NAMES = {
    "patient_id": "same_patient",
    "lesion_id": "same_lesion",
    "exam_id": "same_exam",
    "study_id": "same_study",
    "series_id": "same_series",
    "institution_id": "from_site",
    "device_id": "from_device",
    "dataset_id": "from_dataset",
    "source_version": "from_version",
}


@dataclass(slots=True)
class EvidenceGraph:
    graph: nx.Graph
    component_map: dict[str, str]
    hard_components: list[set[str]]


def build_evidence_graph(
    manifest: pd.DataFrame,
    verified_pairs: Iterable[VerificationResult],
    config: AuditConfig,
) -> EvidenceGraph:
    """Build the graph and compute hard sample components."""

    graph = nx.Graph()
    sample_ids = set(manifest["sample_id"].astype(str))
    for _, row in manifest.iterrows():
        sample_id = str(row["sample_id"])
        sample_node = f"sample:{sample_id}"
        graph.add_node(sample_node, node_type="sample", sample_id=sample_id)
        for column, node_type in ENTITY_NODE_COLUMNS.items():
            value = row.get(column)
            if pd.isna(value) or str(value) == "":
                continue
            entity_node = f"{node_type}:{value}"
            graph.add_node(entity_node, node_type=node_type)
            hard = column in config.splitting.hard_identity_columns
            graph.add_edge(
                sample_node,
                entity_node,
                relation=ENTITY_EDGE_NAMES[column],
                hard=hard,
                confidence=1.0,
            )
        for column in ("parent_sample_id", "derived_from"):
            parent = row.get(column)
            if pd.isna(parent) or str(parent) not in sample_ids:
                continue
            graph.add_edge(
                sample_node,
                f"sample:{parent}",
                relation="derived_from",
                hard=True,
                confidence=1.0,
            )
    for result in verified_pairs:
        graph.add_edge(
            f"sample:{result.sample_a}",
            f"sample:{result.sample_b}",
            relation=result.relation,
            hard=result.status == "hard",
            confidence=result.confidence,
            evidence=result.evidence,
        )

    hard_graph = nx.Graph()
    hard_graph.add_nodes_from(graph.nodes(data=True))
    hard_graph.add_edges_from(
        (left, right, data)
        for left, right, data in graph.edges(data=True)
        if bool(data.get("hard"))
    )
    components: list[set[str]] = []
    component_map: dict[str, str] = {}
    sample_nodes = {
        node for node, data in graph.nodes(data=True) if data.get("node_type") == "sample"
    }
    for nodes in nx.connected_components(hard_graph):
        samples = sorted(node.split(":", 1)[1] for node in nodes if node in sample_nodes)
        if not samples:
            continue
        component_id = f"component_{len(components):06d}"
        sample_set = set(samples)
        components.append(sample_set)
        component_map.update({sample_id: component_id for sample_id in samples})
    return EvidenceGraph(graph, component_map, components)
