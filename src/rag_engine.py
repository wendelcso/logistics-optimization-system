"""Grounded policy RAG engine with section-aware chunking, hybrid retrieval, and citations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence
import unicodedata


DEFAULT_POLICIES_DIR = Path("docs/policies")

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "for", "to", "from", "with", "by",
    "and", "or", "is", "are", "was", "were", "be", "what", "when", "where", "which",
    "how", "many", "much", "does", "do", "can", "should", "must", "any", "all",
    "o", "os", "a", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no",
    "na", "nos", "nas", "para", "por", "com", "sem", "e", "ou", "que", "qual",
    "quais", "quando", "onde", "como", "quanto", "quantos", "se", "ao", "aos",
    "pelo", "pela", "sobre", "entre", "ate", "ser", "esta", "sao", "tem", "pode",
    "esse", "essa", "isso", "este", "esta", "isto", "aqui", "significa", "explique",
    "this", "that", "mean", "means", "explain", "defined",
}

BILINGUAL_MAP: Dict[str, str] = {
    "chuva": "rain",
    "chuvas": "rain",
    "precipitacao": "precipitation",
    "temporal": "storm",
    "tempestade": "storm",
    "alagamento": "flood",
    "inundacao": "flood",
    "enchente": "flood",
    "inundaveis": "flood",
    "capacidade": "capacity",
    "frota": "fleet",
    "veiculo": "vehicle",
    "veiculos": "vehicle",
    "caminhao": "truck",
    "caminhoes": "truck",
    "horario": "hour",
    "horarios": "hour",
    "pico": "peak",
    "restricao": "restriction",
    "restricoes": "restriction",
    "estoque": "stock",
    "seguranca": "safety",
    "ruptura": "stockout",
    "reposicao": "replenishment",
    "perecivel": "perishable",
    "padaria": "padaria",
    "bebidas": "bebidas",
    "alimentos": "alimentos",
    "limpeza": "limpeza",
    "higiene": "higiene",
    "alerta": "alert",
    "alertas": "alert",
    "severidade": "severity",
    "notificacao": "notification",
    "gerente": "manager",
    "gerentes": "manager",
    "atraso": "delay",
    "rota": "route",
    "rotas": "route",
    "desvio": "reroute",
    "autonomia": "autonomy",
    "custo": "cost",
    "excesso": "overflow",
    "terceirizado": "subcontract",
    "subcontratacao": "subcontract",
    "demanda": "demand",
    "aumento": "surge",
    "pico_demanda": "surge",
    "emergencia": "emergency",
    "critico": "critical",
    "critica": "critical",
    "moderado": "moderate",
    "moderada": "moderate",
    "prazo": "sla",
    "limite": "threshold",
    "limites": "threshold",
    "tabela": "table",
    "centro": "downtown",
    "padrao": "standard",
    "cinco": "five",
    "somando": "total",
    "metrica": "metrics",
    "metricas": "metrics",
    "avaliacao": "evaluation",
    "benchmark": "benchmark",
    "acuracia": "accuracy",
    "alucinacao": "hallucination",
    "abstencao": "abstention",
    "erro": "error",
}


@dataclass(frozen=True)
class PolicyChunk:
    """Section-level policy chunk with exact file and line provenance."""

    source: str
    section: str
    line_start: int
    line_end: int
    text: str
    score: float = 0.0

    @property
    def citation(self) -> str:
        """Return canonical citation string."""
        return f"[{self.source} § {self.section} (L{self.line_start}-L{self.line_end})]"


@dataclass
class RagResponse:
    """Structured RAG retrieval and grounded response payload."""

    query: str
    mode: str
    abstained: bool
    results: List[PolicyChunk] = field(default_factory=list)
    answer: str = ""
    citations: List[str] = field(default_factory=list)


def strip_accents(text: str) -> str:
    """Remove diacritics while preserving ASCII characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_tokens(text: str) -> List[str]:
    """Normalize text into lowercase, accent-free, bilingual-aligned tokens."""
    clean = strip_accents(text).lower()
    raw_tokens = re.findall(r"[a-z0-9_]+", clean)
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        mapped = BILINGUAL_MAP.get(tok, tok)
        tokens.append(mapped)
        if mapped != tok:
            tokens.append(tok)
    return tokens


def load_policy_chunks(policies_dir: Path = DEFAULT_POLICIES_DIR) -> List[PolicyChunk]:
    """Parse Markdown policy documents into section-aware chunks with line ranges."""
    if not policies_dir.exists():
        return []

    chunks: List[PolicyChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        lines = md_path.read_text(encoding="utf-8").splitlines()
        rel_source = md_path.as_posix()
        doc_title = md_path.stem
        current_section = doc_title
        section_start = 1
        buffer: List[str] = []

        for idx, line in enumerate(lines, start=1):
            if line.startswith("# "):
                doc_title = line[2:].strip()
                if not buffer:
                    current_section = doc_title
                    section_start = idx
                continue
            if line.startswith("## "):
                if buffer and any(item.strip() for item in buffer):
                    chunks.append(
                        PolicyChunk(
                            source=rel_source,
                            section=current_section,
                            line_start=section_start,
                            line_end=idx - 1,
                            text="\n".join(buffer).strip(),
                        )
                    )
                current_section = line[3:].strip()
                section_start = idx
                buffer = [line]
            else:
                buffer.append(line)

        if buffer and any(item.strip() for item in buffer):
            chunks.append(
                PolicyChunk(
                    source=rel_source,
                    section=current_section,
                    line_start=section_start,
                    line_end=len(lines),
                    text="\n".join(buffer).strip(),
                )
            )
    return chunks


class PolicyRagEngine:
    """Retrieves grounded policy excerpts using baseline or hybrid BM25+TF-IDF scoring."""

    def __init__(
        self,
        policies_dir: Path = DEFAULT_POLICIES_DIR,
        min_score: float = 0.25,
    ) -> None:
        self.policies_dir = policies_dir
        self.min_score = min_score
        self.chunks = load_policy_chunks(policies_dir)
        self._doc_tokens: List[List[str]] = [
            normalize_tokens(f"{chunk.section} {chunk.text}") for chunk in self.chunks
        ]
        self._section_tokens: List[set[str]] = [
            set(normalize_tokens(chunk.section)) for chunk in self.chunks
        ]
        self._idf = self._compute_idf(self._doc_tokens)
        self._avg_len = (
            sum(len(toks) for toks in self._doc_tokens) / max(1, len(self._doc_tokens))
        )

    @staticmethod
    def _compute_idf(docs: Sequence[Sequence[str]]) -> Dict[str, float]:
        n_docs = len(docs)
        df: Dict[str, int] = {}
        for tokens in docs:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        return {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def _score_baseline(self, query: str) -> List[PolicyChunk]:
        """Naive baseline: case-sensitive raw token overlap with no threshold."""
        q_tokens = set(re.findall(r"[A-Za-z0-9_]+", query))
        scored: List[PolicyChunk] = []
        for chunk in self.chunks:
            c_tokens = set(re.findall(r"[A-Za-z0-9_]+", chunk.text))
            overlap = len(q_tokens & c_tokens)
            score = overlap / max(1, len(q_tokens))
            scored.append(
                PolicyChunk(
                    source=chunk.source,
                    section=chunk.section,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored

    def _score_hybrid(self, query: str) -> List[PolicyChunk]:
        """Normalized BM25 + TF-IDF cosine + section heading boost."""
        q_tokens = normalize_tokens(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        k1 = 1.5
        b = 0.75

        scored: List[PolicyChunk] = []
        for idx, chunk in enumerate(self.chunks):
            d_tokens = self._doc_tokens[idx]
            if not d_tokens:
                continue
            tf_counts: Dict[str, int] = {}
            for tok in d_tokens:
                tf_counts[tok] = tf_counts.get(tok, 0) + 1

            bm25 = 0.0
            for tok in q_set:
                if tok not in tf_counts:
                    continue
                idf = self._idf.get(tok, 0.0)
                tf = tf_counts[tok]
                denom = tf + k1 * (1.0 - b + b * (len(d_tokens) / max(1.0, self._avg_len)))
                bm25 += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))

            # Normalize BM25 by query length and weight by query-term coverage
            matched_terms = len(q_set & set(d_tokens))
            coverage = matched_terms / max(1, len(q_set))
            bm25_norm = (bm25 / max(1.0, len(q_set) * 1.6)) * (0.4 + 0.6 * coverage)

            # Heading overlap boost + exact identifier boost (e.g. LJ_02, SKU_05, VEI_05)
            sec_overlap = len(q_set & self._section_tokens[idx]) / max(1, len(q_set))
            id_matches = sum(
                1
                for code in re.findall(r"(?:LJ|VEI|SKU|CD)_[0-9]{2}", query.upper())
                if code in chunk.text.upper()
            )
            final_score = bm25_norm + (0.25 * sec_overlap) + (0.35 * id_matches)

            scored.append(
                PolicyChunk(
                    source=chunk.source,
                    section=chunk.section,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    text=chunk.text,
                    score=round(final_score, 4),
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored

    def query(
        self,
        question: str,
        top_k: int = 2,
        mode: str = "hybrid",
        lang: str = "en",
    ) -> RagResponse:
        """Retrieve relevant policy chunks and build a grounded answer with citations."""
        if not self.chunks:
            msg = (
                "Evidencia insuficiente: nenhum documento de politica encontrado em docs/policies/."
                if lang == "pt"
                else "Insufficient evidence: no policy documents found in docs/policies/."
            )
            return RagResponse(
                query=question,
                mode=mode,
                abstained=True,
                answer=msg,
            )

        if mode == "baseline":
            ranked = self._score_baseline(question)
            selected = ranked[:top_k]
            citations = [c.citation for c in selected]
            body = "\n\n".join(f"{c.text}\nSource: {c.citation}" for c in selected)
            return RagResponse(
                query=question,
                mode=mode,
                abstained=False,
                results=selected,
                answer=body,
                citations=citations,
            )

        ranked = self._score_hybrid(question)
        if not ranked or ranked[0].score < self.min_score:
            abstain_msg = (
                "Evidencia insuficiente nos documentos de politica e metricas para responder com seguranca. "
                "Consulte a documentacao operacional ou reformule a pergunta."
                if lang == "pt"
                else "Insufficient evidence in policy documents to answer this question safely. "
                "Please consult operations leadership or verify the relevant policy document."
            )
            return RagResponse(
                query=question,
                mode=mode,
                abstained=True,
                results=[],
                answer=abstain_msg,
                citations=[],
            )

        top_score = ranked[0].score
        selected = [
            chunk
            for chunk in ranked[:top_k]
            if chunk.score >= max(self.min_score, top_score * 0.55)
        ]
        citations = [chunk.citation for chunk in selected]
        summary_lines: List[str] = []
        lang_tag = "**PT-BR:**" if lang == "pt" else "**EN-US:**"
        for chunk in selected:
            clean_lines = [
                ln.strip()
                for ln in chunk.text.splitlines()
                if ln.strip() and not ln.startswith("## ")
            ]
            localized = [
                ln.replace(f"- {lang_tag}", "").replace(lang_tag, "").strip()
                for ln in clean_lines
                if lang_tag in ln
            ]
            excerpt = " ".join(localized if localized else clean_lines)
            summary_lines.append(f"- {excerpt} {chunk.citation}")

        return RagResponse(
            query=question,
            mode=mode,
            abstained=False,
            results=selected,
            answer="\n".join(summary_lines),
            citations=citations,
        )
