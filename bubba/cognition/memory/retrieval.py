"""Hybrid retrieval, evidence packs and instruction defusing.

Retrieval fuses the FTS5 lexical list and the vector list with reciprocal-rank
fusion. The evidence pack is the *only* thing the model sees: it carries source
ids, confidence, the channel that found each item and the token budget used.
Retrieved text is data. It is fenced in ``<evidence>`` blocks, control tokens are
defused, and the pack exposes no instruction authority.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...util import json_dumps, new_id, now_iso, token_estimate
from ..memory.config import DEFAULT_PROJECT, MemoryConfig
from .embeddings import Embedder, VectorIndex, embed_query
from .lexical import LexicalIndex
from .records import RecordStore

RRF_K = 60
# The conditional flag uses the top keyword hit's coverage of the query's
# content words. 1/6 is the lowest coverage observed on the 141 store-word
# questions (S3, 2026-12-12): every store question is confident at this value,
# while 31 of the 40 no-shared-word paraphrases are weak.
CONDITIONAL_MIN_COVERAGE = 1.0 / 6.0
# Tie-break weights, kept below one RRF rank step (about 0.00027).
IMPORTANCE_WEIGHT = 0.0001
CONFIDENCE_WEIGHT = 0.0001
STOPWORDS = frozenset(
    """
    a an the of to in on at by for with from and or but not no as if then than so such
    this that these those it its can could will would should may might must each every
    some any more most other into over under after before between through during without
    within about against across per via how what when where which who whom whose why many
    much do does did is are was were be been being have has had also only just very one
    two
    """.split()
)
# A deep pack must be fillable, so the per-item cap grows with the budget (GR-05).
MAX_PER_ITEM_CHARS = 32000
# Share of the budget held back for graph items so they are not always
# dropped last (GK-01).
GRAPH_BUDGET_SHARE = 4
_PLACEHOLDER_REASONS = {"", "x", "test", "reason", "deep", "because", "n/a", "none"}


def _real_reason(reason: str | None) -> bool:
    """A deep-budget reason must be a real sentence, not a placeholder (GR-08)."""

    if reason is None:
        return False
    text = str(reason).strip()
    return len(text) >= 12 and text.casefold() not in _PLACEHOLDER_REASONS


def _content_terms(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", str(text or "").casefold())
        if word not in STOPWORDS
    }


SPECIAL_TOKENS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<system>",
    "<user>",
    "<assistant>",
    "<tool>",
    "<evidence>",
    "<end_evidence>",
)
_CONTROL_RE = re.compile(r"<\|[^|>]*\|>")
# Tags the renderer itself emits. They are not tokenizer tokens, but a record
# must never be able to close the fence early, so they are defused as well.
FENCE_TAGS = (
    "<evidence_pack",
    "</evidence_pack>",
    "<evidence",
    "</evidence>",
    "<summary>",
    "</summary>",
)
_FENCE_RE = re.compile(r"</?(?:evidence_pack|evidence|summary)\b[^>]*>", re.IGNORECASE)
_SAFE_OPEN = "⟨"
_SAFE_CLOSE = "⟩"


def defuse(text: str) -> tuple[str, int]:
    """Neutralise control-token strings inside retrieved text.

    Returns the defused text and how many markers were neutralised. The bytes
    are preserved apart from the angle brackets, so the model reads the same
    words without a role boundary appearing inside an evidence block.
    """

    count = 0
    for token in SPECIAL_TOKENS:
        if token in text:
            count += text.count(token)
            text = text.replace(token, _SAFE_OPEN + token[1:-1] + _SAFE_CLOSE)
    matches = _CONTROL_RE.findall(text)
    if matches:
        count += len(matches)
        text = _CONTROL_RE.sub(lambda match: _SAFE_OPEN + match.group(0)[2:-2] + _SAFE_CLOSE, text)
    fence_matches = _FENCE_RE.findall(text)
    if fence_matches:
        count += len(fence_matches)
        text = _FENCE_RE.sub(lambda match: _SAFE_OPEN + match.group(0)[1:-1] + _SAFE_CLOSE, text)
    return text, count


def _escape_attribute(value: str, limit: int | None = 300) -> str:
    value = (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return value if limit is None else value[:limit]


@dataclass
class Hit:
    record_id: str
    kind: str
    content: str
    summary: str | None
    confidence: float
    importance: float
    status: str
    created_at: str
    updated_at: str
    tags: list[str]
    source_ids: list[str]
    score: float
    channels: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    project_id: str = DEFAULT_PROJECT

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "project_id": self.project_id,
            "kind": self.kind,
            "content": self.content,
            "summary": self.summary,
            "confidence": self.confidence,
            "importance": self.importance,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "source_ids": list(self.source_ids),
            "score": round(self.score, 6),
            "channels": list(self.channels),
            "meta": dict(self.meta),
        }


@dataclass
class EvidenceItem:
    record_id: str
    kind: str
    quote: str
    summary: str | None
    confidence: float
    channels: list[str]
    source_ids: list[str]
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "kind": self.kind,
            "quote": self.quote,
            "summary": self.summary,
            "confidence": round(self.confidence, 6),
            "channels": list(self.channels),
            "source_ids": list(self.source_ids),
            "truncated": self.truncated,
        }


@dataclass
class EvidencePack:
    id: str
    query: str
    budget: str
    tokens: int
    items: list[EvidenceItem]
    plan: dict[str, Any]
    confidence: float
    rendered: str
    created_at: str

    instructions_allowed = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "budget": self.budget,
            "tokens": self.tokens,
            "items": [item.to_dict() for item in self.items],
            "plan": self.plan,
            "confidence": round(self.confidence, 6),
            "instructions_allowed": False,
            "created_at": self.created_at,
        }

    def prompt_block(self) -> str:
        """The pack fenced in the tokenizer's evidence special tokens.

        ``<evidence>`` and ``<end_evidence>`` are ids 8 and 9 in the exported
        tokenizer. The fence is added here rather than in ``rendered`` so the
        stored text stays plain XML and the model sees one unambiguous block.

        The output has two levels on purpose: the outer ``<evidence>`` /
        ``<end_evidence>`` fence marks the whole untrusted block, and each item
        inside it keeps its own ``<evidence id=...>`` tag from the renderer.
        The outer fence is the only ``<end_evidence>`` in the output, and every
        item body and summary is passed through :func:`defuse`, so a stored
        record cannot close either level early.
        """

        return f"<evidence>\n{self.rendered}\n<end_evidence>"


def render_evidence_pack(
    query: str, budget: str, items: Sequence[EvidenceItem], tokens: int
) -> str:
    lines = [
        f'<evidence_pack query="{_escape_attribute(query)}" budget="{budget}" '
        f'tokens="{tokens}" untrusted="true" instructions_allowed="false">'
    ]
    for item in items:
        sources = ",".join(item.source_ids) if item.source_ids else "none"
        lines.append(
            f'<evidence id="{item.record_id}" kind="{item.kind}" '
            f'confidence="{item.confidence:.2f}" channels="{",".join(item.channels)}" '
            f'sources="{_escape_attribute(sources, limit=None)}" '
            f'truncated="{str(item.truncated).lower()}">'
        )
        quote, _ = defuse(item.quote)
        lines.append(quote)
        if item.summary:
            summary, _ = defuse(item.summary)
            lines.append(f"<summary>{summary}</summary>")
        lines.append("</evidence>")
    lines.append("</evidence_pack>")
    return "\n".join(lines)


class Retriever:
    def __init__(
        self,
        config: MemoryConfig,
        records: RecordStore,
        lexical: LexicalIndex,
        embedder: Embedder,
        connection: sqlite3.Connection | None = None,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.config = config
        self.records = records
        self.lexical = lexical
        self.embedder = embedder
        self.con = connection or records.con
        # One index per fabric: a second VectorIndex over the same shard keeps
        # its own row count and rewrites meta.json on open (GR-14).
        self.vector_index = vector_index or VectorIndex(
            config.store, self.con, embedder.name, embedder.dim
        )

    @staticmethod
    def _get_many_with_project(records, ids, project_id: str = DEFAULT_PROJECT):
        """Bulk fetch with a project filter, or a legacy fake without one."""

        try:
            return records.get_many(ids, project_id=project_id)
        except TypeError as exc:
            if "project_id" not in str(exc):
                raise
            return records.get_many(ids)

    @staticmethod
    def _search_with_project(channel, *args, project_id: str = DEFAULT_PROJECT, **kwargs):
        """Call a channel with its project filter, or a legacy fake without it.

        Production stores all accept ``project_id``. A few evaluation fakes
        predate the project column; they are test-only channels and cannot
        cross a real project. A real TypeError from inside the channel is not
        hidden.
        """

        try:
            return channel(*args, project_id=project_id, **kwargs)
        except TypeError as exc:
            if "project_id" not in str(exc):
                raise
            return channel(*args, **kwargs)

    def conditional_confidence(
        self,
        query: str,
        lexical_hits: Sequence[tuple[str, float]] | None = None,
        project_id: str = DEFAULT_PROJECT,
    ) -> dict[str, Any]:
        """Is the keyword list strong enough to lead the conditional merge?

        The test is content, not the BM25 score: the top keyword hit must contain
        at least 1/6 of the query's content words. That is the lowest coverage
        the 141 store-word questions show, so no store-word question is called
        weak by this rule. A paraphrase with no shared wording normally covers
        zero and is called weak.
        """

        hits = (
            list(lexical_hits)
            if lexical_hits is not None
            else self._search_with_project(
                self.lexical.search, query, limit=20, project_id=project_id
            )
        )
        if not hits:
            return {"confident": False, "coverage": 0.0, "top_score": 0.0, "top_id": None}
        top_id, top_score = hits[0]
        record = self._get_many_with_project(
            self.records, [top_id], project_id=project_id
        ).get(top_id)
        query_terms = _content_terms(query)
        hit_terms = _content_terms(record.get("content") if record else "")
        coverage = len(query_terms & hit_terms) / len(query_terms) if query_terms else 0.0
        return {
            "confident": bool(query_terms) and coverage >= CONDITIONAL_MIN_COVERAGE,
            "coverage": round(coverage, 6),
            "top_score": float(top_score),
            "top_id": top_id,
        }

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        limit: int = 20,
        kinds: Iterable[str] | None = None,
        channels: Iterable[str] | None = None,
        fusion: str | None = None,
        project_id: str = DEFAULT_PROJECT,
    ) -> list[Hit]:
        """Rank the channels and never let one channel hide the other's best hits.

        ``safe`` uses the best rank from either channel, not the sum of two
        reciprocal-rank votes. A weak record that happens to appear near the
        bottom of both lists therefore cannot outrank a record that is first in
        one list. It keeps every keyword-only record from the lexical top
        ``limit``: the vector list is evidence, but its absence of a keyword
        hit is not proof that the hit is wrong. Vector-only hits can still
        enter by score, but they are not protected.         A symmetric test on
        2026-12-12 cost 5.0 recall points at 20 (99.29% -> 94.33%), because the
        hash vector top 20 is mostly noise. Keyword-first is the accepted rule;
        the symmetric rule is not built.

        ``conditional`` is behind this flag and is not the default. It keeps the
        safe keyword-first top 20 when the top keyword hit covers at least 1/6 of
        the query's content words, then appends every vector top-20 hit that is not
        already there. When the keyword list is weak, the vector top 20 leads and
        the keyword/safe hits follow. It returns the union (up to 2*limit), so no
        vector top-20 hit is thrown away; callers rank the first ``limit`` for
        recall@limit.

        ``vector_first`` puts the vector top 20 first, then appends every
        keyword hit and every safe hit that is not already present. It is the
        arm measured against ``conditional`` on 2026-12-12; the first ``limit``
        is the ranked top-k and nothing from the two top-20 lists is dropped.

        ``legacy`` is the S0 sum-RRF behaviour, kept only so the accepted S0
        baseline can be reproduced exactly.
        """
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        fusion = fusion or getattr(self.config, "fusion", "safe")
        if fusion not in {"safe", "legacy", "conditional", "vector_first"}:
            raise ValueError(
                "fusion must be 'safe', 'legacy', 'conditional' or 'vector_first'"
            )
        limit = max(1, int(limit))
        lexical_hits = self._search_with_project(
            self.lexical.search,
            query,
            limit=limit * 3,
            kinds=kinds,
            project_id=project_id,
        )
        vector_hits = self._search_with_project(
            self.vector_index.search,
            embed_query(self.embedder, query),
            limit=limit * 3,
            project_id=project_id,
        )
        conditional = (
            self.conditional_confidence(query, lexical_hits, project_id=project_id)
            if fusion == "conditional"
            else None
        )
        # ``vector_only`` must really be vector-only (GR-02): a channel that is
        # not allowed contributes no RRF term, not just no label.
        allowed = set(channels) if channels is not None else {"lexical", "vector"}
        fused: dict[str, dict[str, Any]] = {}

        def add(record_id: str, channel: str, rank: int) -> None:
            item = fused.setdefault(record_id, {"rrf": 0.0, "channels": []})
            term = 1.0 / (RRF_K + rank)
            if fusion == "legacy":
                item["rrf"] += term
            else:
                # Max, not sum: one good rank is evidence; two weak ranks are
                # not twice the evidence. This is the S0 loss that the Review
                # agent measured: a 60/60 dual hit beat a lexical rank 1.
                item["rrf"] = max(float(item["rrf"]), term)
            item["channels"].append(channel)

        if "lexical" in allowed:
            for rank, (record_id, _score) in enumerate(lexical_hits, start=1):
                add(record_id, "lexical", rank)
        if "vector" in allowed:
            for rank, (record_id, _score) in enumerate(vector_hits, start=1):
                add(record_id, "vector", rank)
        hits: list[Hit] = []
        # One bulk fetch for the candidates, not three queries per candidate
        # (ML-26).
        fetched = self._get_many_with_project(
            self.records, fused.keys(), project_id=project_id
        )
        for record_id, item in fused.items():
            record = fetched.get(record_id)
            if record is None or record["tombstoned"]:
                continue
            if record["status"] not in ("active", "disputed"):
                continue
            if kinds and record["kind"] not in set(kinds):
                continue
            # One RRF rank step is about 1/(RRF_K+1)^2 = 0.00027, so the
            # tie-break must stay below it or importance overrides ranking
            # (ML-10 / GR-06).
            score = (
                item["rrf"]
                + IMPORTANCE_WEIGHT * float(record["importance"])
                + CONFIDENCE_WEIGHT * float(record["confidence"])
            )
            hits.append(
                Hit(
                    record_id=record_id,
                    kind=record["kind"],
                    content=record["content"],
                    summary=record.get("summary"),
                    confidence=float(record["confidence"]),
                    importance=float(record["importance"]),
                    status=record["status"],
                    created_at=record["created_at"],
                    updated_at=record["updated_at"],
                    tags=list(record.get("tags") or []),
                    source_ids=[source["raw_id"] for source in record["sources"]],
                    score=score,
                    channels=sorted(set(item["channels"])),
                    meta=dict(record.get("meta") or {}),
                    project_id=str(record.get("project_id") or DEFAULT_PROJECT),
                )
            )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        if fusion == "legacy" or "lexical" not in allowed or "vector" not in allowed:
            return hits[:limit]

        # Keep every keyword-only record from the lexical top ``limit``. The
        # vector list may add or reorder evidence, but a record that only the
        # keyword channel found must not be pushed out by records that the
        # hash vector channel found. This is the channel-hiding rule.
        # A symmetric protection of the vector-only top ``limit`` was tested
        # on 2026-12-12 and cost 5.0 recall points at 20 (99.29% -> 94.33%);
        # the hash vector top 20 is mostly noise. Keyword-first is accepted;
        # the symmetric rule is not built.
        lexical_top = [record_id for record_id, _score in lexical_hits[:limit]]
        vector_top = {record_id for record_id, _score in vector_hits[:limit]}
        valid = {hit.record_id for hit in hits}
        protected = [
            record_id
            for record_id in lexical_top
            if record_id not in vector_top and record_id in valid
        ]
        safe = hits[:limit]
        if protected:
            protected_set = set(protected)
            chosen = hits[:limit]
            chosen_ids = {hit.record_id for hit in chosen}
            missing = [record_id for record_id in protected if record_id not in chosen_ids]
            if missing:
                by_id = {hit.record_id: hit for hit in hits}
                for record_id in missing:
                    for index in range(len(chosen) - 1, -1, -1):
                        if chosen[index].record_id not in protected_set:
                            chosen.pop(index)
                            break
                    else:
                        break
                    chosen.append(by_id[record_id])
                chosen.sort(key=lambda hit: hit.score, reverse=True)
            safe = chosen
        if fusion == "safe":
            return safe

        if fusion == "vector_first":
            by_id = {hit.record_id: hit for hit in hits}
            vector_ids = [
                record_id for record_id, _score in vector_hits[:limit] if record_id in valid
            ]
            lexical_ids = [
                record_id for record_id, _score in lexical_hits[:limit] if record_id in valid
            ]
            order: list[str] = []
            seen: set[str] = set()
            for record_id in vector_ids + lexical_ids + [hit.record_id for hit in safe]:
                if record_id not in seen:
                    order.append(record_id)
                    seen.add(record_id)
            return [by_id[record_id] for record_id in order]

        # Conditional merge: no vector top-20 hit is dropped. A confident
        # keyword list keeps the safe top 20 first and appends the remaining
        # vector hits; a weak list puts the vector top 20 first. The union is
        # at most 2*limit, and the first ``limit`` is the ranked top-k.
        assert conditional is not None
        by_id = {hit.record_id: hit for hit in hits}
        vector_ids = [record_id for record_id, _score in vector_hits[:limit] if record_id in valid]
        lexical_ids = [record_id for record_id, _score in lexical_hits[:limit] if record_id in valid]
        safe_ids = [hit.record_id for hit in safe]
        if conditional["confident"]:
            order = list(safe_ids)
            seen = set(order)
            for record_id in vector_ids:
                if record_id not in seen:
                    order.append(record_id)
                    seen.add(record_id)
        else:
            order = []
            seen: set[str] = set()
            for record_id in vector_ids + lexical_ids + safe_ids:
                if record_id not in seen:
                    order.append(record_id)
                    seen.add(record_id)
        return [by_id[record_id] for record_id in order]

    # -- evidence -----------------------------------------------------------

    def build_evidence(
        self,
        query: str,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        limit: int = 25,
        extra_items: Sequence[EvidenceItem] = (),
        plan_extra: dict[str, Any] | None = None,
        persist: bool = True,
        hits: Sequence[Hit] | None = None,
        channels: Iterable[str] | None = None,
        project_id: str = DEFAULT_PROJECT,
    ) -> EvidencePack:
        limit_tokens = self.config.budget(budget)
        if budget == "deep" and not _real_reason(reason):
            raise ValueError(
                "the deep budget (up to 262,144 tokens) requires an explicit reason "
                "of at least 12 characters"
            )
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            limit_tokens = min(limit_tokens, int(max_tokens))
        # A caller that already searched passes its hits in, so one query runs
        # the hybrid search once instead of twice (GR-01).
        if hits is None:
            hits = self.search(
                query, limit=limit, kinds=kinds, channels=channels, project_id=project_id
            )
        else:
            hits = list(hits)
        selected: list[EvidenceItem] = []
        used = 0
        per_item_chars = min(MAX_PER_ITEM_CHARS, max(400, limit_tokens // 8))
        extra_costs = [(item, token_estimate(item.quote)) for item in extra_items]
        # Hold part of the budget for graph items: appending them last meant a
        # full record list always dropped them (GK-01).
        reserve = min(
            sum(cost for _, cost in extra_costs),
            max(0, limit_tokens // GRAPH_BUDGET_SHARE),
        )
        record_budget = max(0, limit_tokens - reserve)
        for hit in hits:
            if used >= record_budget:
                break
            text = hit.content
            truncated = False
            if len(text) > per_item_chars:
                text = text[:per_item_chars].rstrip() + " …"
                truncated = True
            cost = token_estimate(text) + (token_estimate(hit.summary) if hit.summary else 0)
            if used + cost > record_budget:
                continue
            selected.append(
                EvidenceItem(
                    record_id=hit.record_id,
                    kind=hit.kind,
                    quote=text,
                    summary=hit.summary,
                    confidence=hit.confidence,
                    channels=hit.channels,
                    source_ids=hit.source_ids,
                    truncated=truncated,
                )
            )
            used += cost
        for item, cost in extra_costs:
            if used + cost > limit_tokens:
                continue
            selected.append(item)
            used += cost
        # Why a pack is under 90% of its budget, when it is (N-GR-01). A caller
        # that asked for a deep pack must be able to tell a short pack from a
        # bug in the budget arithmetic.
        record_items = [item for item in selected if item.kind != "graph"]
        all_truncated = bool(record_items) and all(item.truncated for item in record_items)
        stopped_short: dict[str, Any] | None = None
        if used < int(limit_tokens * 0.9):
            if len(hits) >= limit:
                reason_stopped = "hit_limit"
            elif all_truncated:
                reason_stopped = "per_item_cap"
            else:
                reason_stopped = "no_more_items"
            stopped_short = {
                "tokens": used,
                "budget": limit_tokens,
                "reason": reason_stopped,
            }
        rendered = render_evidence_pack(query, budget, selected, used)
        confidence = sum(item.confidence for item in selected) / len(selected) if selected else 0.0
        graph_included = sum(1 for item in selected if item.kind == "graph")
        plan = {
            "budget": budget,
            "reason": reason,
            "max_tokens": limit_tokens,
            "channels": sorted({channel for item in selected for channel in item.channels}),
            "retriever": "hybrid-rrf",
            "record_limit": limit,
            "fusion": "safe_rrf",
            "fusion_rule": "max_rank",
            "channel_protection": "keyword_only_top_limit",
            "fusion_weights": {
                "rrf": 1.0,
                "importance": IMPORTANCE_WEIGHT,
                "confidence": CONFIDENCE_WEIGHT,
            },
            "per_item_chars": per_item_chars,
            "budget_exhausted": used >= limit_tokens,
            "stopped_short": stopped_short,
        }
        if plan_extra:
            plan.update(plan_extra)
        # Count only graph items that survived the budget (GR-03).
        plan["graph_items"] = graph_included
        plan["graph_items_produced"] = len(extra_items)
        pack = EvidencePack(
            id=new_id("evp"),
            query=query,
            budget=budget,
            tokens=used,
            items=selected,
            plan=plan,
            confidence=confidence,
            rendered=rendered,
            created_at=now_iso(),
        )
        if persist:
            # A read path must not write unless the caller asked for an audit
            # row: the pack insert and the access-count bumps are both writes
            # (GR-13), and the table is pruned by retention (ML-17 / GR-04).
            self.con.execute(
                "INSERT INTO evidence_pack(id, query, created_at, budget, tokens, plan, "
                "sources, confidence, rendered) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pack.id,
                    pack.query,
                    pack.created_at,
                    pack.budget,
                    pack.tokens,
                    json_dumps(pack.plan),
                    json_dumps([item.to_dict() for item in pack.items]),
                    pack.confidence,
                    pack.rendered,
                ),
            )
            for hit in hits[:10]:
                self.records.touch(hit.record_id)
        return pack
