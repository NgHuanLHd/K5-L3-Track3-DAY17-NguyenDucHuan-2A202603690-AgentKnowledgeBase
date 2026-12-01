"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    text = canon(question)
    taken = [False] * len(text)                 # characters already claimed by a longer label
    out: list[str] = []
    for label, node in _labels(g):
        if len(label.split()) == 1 and len(label) < 4:
            continue
        for m in re.finditer(r"(?<![\w.])" + re.escape(label) + r"(?![\w])", text):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = [True] * (m.end() - m.start())
            if node not in out:
                out.append(node)
    for c in get_retriever().search(question, k_pages):
        pid = f"page:{c['slug']}"
        if pid in g and pid not in out:
            out.append(pid)
    return out


def _labels(g) -> list[tuple[str, str]]:
    """(canonical label, node id) for Symbol/Entity nodes, longest label first."""
    key = id(g)
    if _LABEL_CACHE.get("key") != key:
        pairs = [(canon(d.get("label", n)), n) for n, d in g.nodes(data=True)
                 if d.get("type") not in ("Page", "Section", "Object")]
        _LABEL_CACHE.update(key=key, pairs=sorted((p for p in pairs if p[0]), key=lambda p: (-len(p[0]), p[0])))
    return _LABEL_CACHE["pairs"]


_LABEL_CACHE: dict = {}


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start = [s for s in dict.fromkeys(start) if s in g]
    seed_set = set(start)
    visited = set(start)
    edges: list[tuple] = []
    seen_edges = set()
    queue = deque((s, 0) for s in start)
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue                                 # reached, but do not walk through a hub
        for u, v, k, d in list(g.out_edges(node, keys=True, data=True)) + list(g.in_edges(node, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                edges.append((u, v, d))
            other = v if u == node else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qtok = set(tokenize(question))

    def name(n: str) -> str:                        # pages by slug so the generator can cite them
        return n[5:] if n.startswith("page:") else _label(g, n)

    def cites(u: str, v: str, d: dict) -> list[str]:
        src = d.get("source", "")
        if src and src not in ("derived", "api", "similar"):
            return [src]
        return [n[5:] for n in (u, v) if n.startswith("page:")]

    keep = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in TEXT_RELATIONS]
    keep.sort(key=lambda e: -_edge_score(e[2], qtok, g, e[0], e[1]))
    facts, citations, quoted = [], {}, []
    for u, v, d in keep[:MAX_FACTS]:
        src = cites(u, v, d)
        if d.get("layer") == "llm":
            quoted += src                           # these pages contribute an evidence quote
        line = f"{name(u)} -[{d['relation']}]-> {name(v)}   [{', '.join(src) or d.get('source', '')}]"
        if d.get("evidence"):
            line += f' "{d["evidence"]}"'
        facts.append(line)
        for s in src:
            citations[s] = citations.get(s, 0) + 1

    # passages: reached pages (and fact sources), most cited first, BM25 relevance as tie-break
    retr = get_retriever()
    scores = retr.bm25.scores(tokenize(question))
    best: dict[str, tuple[float, int]] = {}
    for i, c in enumerate(retr.chunks):
        if scores[i] > best.get(c["slug"], (-1.0, -1))[0]:
            best[c["slug"]] = (scores[i], i)
    reached = {n[5:] for n in nodes if n.startswith("page:")} | set(citations)
    ranked = sorted((s for s in reached if s in best),
                    key=lambda s: (-citations.get(s, 0), -best[s][0], s))[:MAX_PAGES]
    passages = [f"[{s}] {retr.chunks[best[s][1]]['text']}" for s in ranked]
    context = "Knowledge-graph facts (head -[RELATION]-> tail [source page] \"evidence\"):\n" \
              + ("\n".join(facts) or "(none)") + "\n\nPassages:\n\n" + "\n\n".join(passages)
    used = list(dict.fromkeys(ranked + [s for s in quoted if s in best]))
    return context, used


TEXT_RELATIONS = {"RELATED", "LINKS_TO", "MENTIONS"}


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


# ------------------------------------------------------------- stretch: global summaries
SUMMARY_SYSTEM = """You summarise one community of a knowledge graph built from the Graph Nexus JavaScript SDK docs.
Using ONLY the facts and page list given, write a compact report:
# <short community title>
<2 sentences: what this cluster is about>
## Facts
- <up to 12 bullets; keep exact API names, options, defaults, limits, and list items in full; end each with [page-slug]>
Do not invent anything."""


def communities(g=None, min_size: int = 3, seed: int = 17) -> list[dict]:
    """Louvain communities over the semantic graph (structural edges dropped), each summarised once by
    the strong model (cached in out/communities.json and in the LLM cache)."""
    import json

    import networkx as nx

    from . import config
    path = config.OUT / "communities.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    g = g or graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1))
        ug.add_edge(u, v, weight=ug.get_edge_data(u, v, {}).get("weight", 0) + w)
    parts = [sorted(c) for c in nx.community.louvain_communities(ug, weight="weight", seed=seed) if len(c) >= min_size]

    def summarise(members: list[str]) -> dict:
        mset = set(members)
        pages = [n[5:] for n in members if n.startswith("page:")]
        facts = []
        for u, v, d in g.edges(data=True):
            if d.get("layer") == "llm" and (u in mset or v in mset):
                facts.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{d['source']}] \"{d.get('evidence', '')}\"")
        others = [_label(g, n) for n in members if not n.startswith("page:")]
        prompt = (f"Pages in this community: {', '.join(pages) or '(none)'}\n"
                  f"Entities: {', '.join(others[:80])}\n\nFacts:\n" + "\n".join(sorted(set(facts))[:80]))
        text = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="strong", max_tokens=900).strip()
        return {"members": members, "pages": pages, "summary": text}

    out = llm.pmap(summarise, parts)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def global_answer(question: str, k: int = 6) -> dict:
    """Global mode (Edge et al., 2024, simplified): rank community summaries by BM25 against the
    question, give the top-k summaries to the shared generator."""
    from .retriever import BM25
    comms = communities()
    bm = BM25([tokenize(c["summary"]) for c in comms])
    top = [comms[i] for i, _ in bm.top(tokenize(question), k)]
    context = "\n\n".join(f"[community {n + 1}] {c['summary']}" for n, c in enumerate(top))
    pages = list(dict.fromkeys(s for c in top for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", c["summary"])))
    return {"answer": generate(question, context), "pages": pages, "communities": len(top),
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
