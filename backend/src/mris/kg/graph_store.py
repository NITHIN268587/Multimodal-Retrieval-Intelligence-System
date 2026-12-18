from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from mris.core.config import Settings, get_settings
from mris.llm.router import RagLLMRouter

ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,}){0,2})\b")
RELATION_PATTERNS = [
    (re.compile(r"\b([A-Z][A-Za-z0-9_-]+)\s+(?:uses|utilizes|leveraged)\s+([A-Z][A-Za-z0-9_-]+)"), "USES"),
    (re.compile(r"\b([A-Z][A-Za-z0-9_-]+)\s+(?:depends on|requires)\s+([A-Z][A-Za-z0-9_-]+)"), "DEPENDS_ON"),
    (re.compile(r"\b([A-Z][A-Za-z0-9_-]+)\s+(?:measures|evaluates|tracks)\s+([A-Z][A-Za-z0-9_-]+)"), "MEASURES"),
    (re.compile(r"\b([A-Z][A-Za-z0-9_-]+)\s+(?:stores|indexes)\s+([A-Z][A-Za-z0-9_-]+)"), "INDEXES"),
]
STOP_ENTITIES = frozenset({"The", "This", "That", "These", "Page", "Table", "When", "Where", "What"})


class EntityNode(BaseModel):
    name: str
    entity_type: str = "Concept"


class RelationEdge(BaseModel):
    source: str
    relation: str
    target: str


class ExtractedGraph(BaseModel):
    entities: list[EntityNode] = Field(default_factory=list)
    relations: list[RelationEdge] = Field(default_factory=list)


class KnowledgeGraphStore:
    """Stores entity-relation graphs in NetworkX (JSON persisted) with optional Neo4j sync."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_local_dirs()
        self._graphs: dict[str, nx.MultiDiGraph] = {}
        self._load_local()

    def _get_graph(self, kb_id: str) -> nx.MultiDiGraph:
        return self._graphs.setdefault(kb_id, nx.MultiDiGraph())

    def _load_local(self) -> None:
        if self.settings.mris_kg_mode != "networkx":
            return
        path = Path(self.settings.mris_kg_local_path)
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            for kb_id, data in raw.items():
                g = nx.MultiDiGraph()
                for n in data.get("nodes", []):
                    g.add_node(n["id"], entity_type=n.get("entity_type", "Concept"))
                for e in data.get("edges", []):
                    g.add_edge(
                        e["source"],
                        e["target"],
                        relation=e.get("relation", "RELATED_TO"),
                        doc_id=e.get("doc_id", ""),
                    )
                self._graphs[kb_id] = g
        except (OSError, json.JSONDecodeError):
            pass

    def _save_local(self) -> None:
        if self.settings.mris_kg_mode != "networkx":
            return
        path = Path(self.settings.mris_kg_local_path)
        payload: dict[str, Any] = {}
        for kb_id, g in self._graphs.items():
            payload[kb_id] = {
                "nodes": [
                    {"id": n, "entity_type": attrs.get("entity_type", "Concept")}
                    for n, attrs in g.nodes(data=True)
                ],
                "edges": [
                    {
                        "source": u,
                        "target": v,
                        "relation": attrs.get("relation", "RELATED_TO"),
                        "doc_id": attrs.get("doc_id", ""),
                    }
                    for u, v, attrs in g.edges(data=True)
                ],
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _heuristic_extract(self, text: str) -> ExtractedGraph:
        entities_seen: dict[str, EntityNode] = {}
        relations: list[RelationEdge] = []

        for match in ENTITY_RE.findall(text):
            clean = match.strip()
            if clean in STOP_ENTITIES or len(clean) < 3:
                continue
            entities_seen.setdefault(clean, EntityNode(name=clean, entity_type="Concept"))

        for pattern, rel_name in RELATION_PATTERNS:
            for src, dst in pattern.findall(text):
                if src not in STOP_ENTITIES and dst not in STOP_ENTITIES:
                    entities_seen.setdefault(src, EntityNode(name=src, entity_type="System"))
                    entities_seen.setdefault(dst, EntityNode(name=dst, entity_type="Component"))
                    relations.append(RelationEdge(source=src, relation=rel_name, target=dst))

        # Link co-occurring entities within the same sentence when explicit relations are sparse
        if not relations and len(entities_seen) >= 2:
            names = list(entities_seen.keys())[:4]
            for i in range(len(names) - 1):
                relations.append(
                    RelationEdge(source=names[i], relation="CO_OCCURS_WITH", target=names[i + 1])
                )
        return ExtractedGraph(entities=list(entities_seen.values())[:15], relations=relations[:15])

    async def extract_and_add(
        self,
        kb_id: str,
        doc_id: str,
        text: str,
        router: RagLLMRouter | None = None,
    ) -> int:
        """Extract entities and relations from text and add them to the KB graph."""
        extracted: ExtractedGraph | None = None
        if router is not None and router.settings.mris_llm_provider != "mock":
            try:
                res = await router.ainvoke_structured(
                    ExtractedGraph,
                    [
                        SystemMessage(
                            content=(
                                "Extract key domain entities and typed directed relations from the "
                                "passage. Keep names concise and canonical."
                            )
                        ),
                        HumanMessage(content=text[:2500]),
                    ],
                )
                if isinstance(res.output, ExtractedGraph) and res.output.entities:
                    extracted = res.output
            except Exception:  # noqa: BLE001 - fall back to heuristic KG extraction
                extracted = None

        if extracted is None:
            extracted = self._heuristic_extract(text)

        g = self._get_graph(kb_id)
        for ent in extracted.entities:
            g.add_node(ent.name, entity_type=ent.entity_type)
        for rel in extracted.relations:
            g.add_node(rel.source, entity_type="Concept")
            g.add_node(rel.target, entity_type="Concept")
            g.add_edge(rel.source, rel.target, relation=rel.relation, doc_id=doc_id)

        self._save_local()
        return len(extracted.entities)

    def expand_query(self, kb_id: str, query: str, max_terms: int = 6) -> dict[str, Any]:
        """Find matching entities in the query and return 1-hop neighbor expansion terms."""
        g = self._get_graph(kb_id)
        q_lower = query.lower()
        matched_nodes = [n for n in g.nodes if str(n).lower() in q_lower]
        triples: list[str] = []
        expansion_terms: list[str] = []

        for node in matched_nodes:
            for _, target, attrs in g.out_edges(node, data=True):
                rel = attrs.get("relation", "RELATED_TO")
                triples.append(f"{node} --[{rel}]--> {target}")
                expansion_terms.append(str(target))
            for source, _, attrs in g.in_edges(node, data=True):
                rel = attrs.get("relation", "RELATED_TO")
                triples.append(f"{source} --[{rel}]--> {node}")
                expansion_terms.append(str(source))

        deduped_terms = list(dict.fromkeys(expansion_terms))[:max_terms]
        return {
            "matched_entities": [str(n) for n in matched_nodes],
            "expansion_terms": deduped_terms,
            "triples": list(dict.fromkeys(triples))[:max_terms],
        }

    def inspect_graph(self, kb_id: str, limit: int = 100) -> dict[str, Any]:
        """Return nodes, edges, and summary counts for the KG Explorer UI."""
        g = self._get_graph(kb_id)
        nodes = [
            {"id": str(n), "entity_type": attrs.get("entity_type", "Concept")}
            for n, attrs in list(g.nodes(data=True))[:limit]
        ]
        edges = [
            {
                "source": str(u),
                "target": str(v),
                "relation": attrs.get("relation", "RELATED_TO"),
                "doc_id": attrs.get("doc_id", ""),
            }
            for u, v, attrs in list(g.edges(data=True))[:limit]
        ]
        return {
            "kb_id": kb_id,
            "node_count": g.number_of_nodes(),
            "edge_count": g.number_of_edges(),
            "nodes": nodes,
            "edges": edges,
        }
