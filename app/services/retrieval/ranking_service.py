import time
import re
import math
from threading import Lock
import onnxruntime as ort
from collections import Counter
import logfire
from flashrank import Ranker, RerankRequest

# Lazy initialization - Ranker is loaded on first use to ensure logfire.configure() has run
_ranker = None
_rank_lock = Lock()

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_FIELD = re.compile(r'(?m)^[ \t-]*["\x27]?([a-z][\w.-]*)["\x27]?[ \t]*:[ \t]*\S')
_NAME = re.compile(r'(?m)^[ \t-]*["\x27]?name["\x27]?[ \t]*:[ \t]*["\x27]?([\w.-]+)')


def prioritize_manifest_fields(query: str, documents: list[str]) -> list[str]:
    """For a named manifest, prefer its assignment then supporting field examples."""
    terms = set(_TOKEN.findall(query.casefold()))
    identifiers = {t for t in terms if '-' in t or '.' in t or '_' in t}
    if not identifiers or not terms.intersection({'manifest', 'yaml', 'field', 'spec', 'configuration'}):
        return documents
    requested = terms - {'spec', 'metadata', 'kind', 'name', 'field', 'manifest', 'the', 'is', 'a'}
    texts = [doc.casefold() for doc in documents]
    assignments = [requested.intersection(_FIELD.findall(doc)) for doc in texts]
    names = [set(_NAME.findall(doc)) for doc in texts]
    exact = [bool(keys and identifiers.intersection(found))
             for keys, found in zip(assignments, names)]
    if not any(exact):
        return documents
    fields = set().union(*(keys for keys, match in zip(assignments, exact) if match))
    # Stable sort preserves the fused ranking inside each tier.
    def priority(i):
        matched = len(fields.intersection(assignments[i]))
        return (not exact[i], -matched, bool(names[i]) and not exact[i] and matched > 0)

    order = sorted(range(len(documents)), key=priority)
    return [documents[i] for i in order]


_GENERIC_KEYS = {"name", "kind", "type", "spec", "metadata", "status", "apiversion",
                 "value", "key", "labels", "resources", "template", "data", "image"}
_CAMEL = re.compile(r"(?m)^[ \t-]*([a-z]\w*[A-Z]\w*)[ \t]*:[ \t]*\S")


def prioritize_field_evidence(query: str, documents: list[str]) -> list[str]:
    """Prefer joint field evidence and bridge prose names to camelCase keys."""
    named = prioritize_manifest_fields(query, documents)
    if named is not documents:
        return named
    words = _TOKEN.findall(query.casefold())
    # Avoid promoting unrelated manifests for a specific resource or an action.
    if any("-" in word or "." in word for word in words):
        return documents
    terms = set(words)
    if "kubectl" in terms and terms & {"status", "running", "progress"}:
        # Match the requested resource, not just any command containing kubectl.
        resources = {t.removesuffix("s") for t in terms if len(t) > 2}
        def checks_resource(doc):
            matches = re.findall(
                r"(?im)^[ \t$]*kubectl\s+(?:get|describe)\s+([a-z0-9-]+)\b", doc
            )
            return any(resource.lower().removesuffix("s") in resources for resource in matches)
        return sorted(documents, key=lambda doc: not checks_resource(doc))

    # Preserve the lowercase first letter of YAML keys. Uppercase output
    # columns such as AGE: or COMPLETIONS: are display labels.
    keys = [{k.casefold() for k in _FIELD.findall(doc)} - _GENERIC_KEYS for doc in documents]
    requested = terms & set().union(*keys)
    if len(requested) >= 2 and terms & {"spec", "fields", "field", "manifest", "yaml"}:
        # Keep the fused ordering within tiers. A definition with both fields
        # is preferable to an example that only assigns one of them.
        order = sorted(range(len(documents)), key=lambda i: -len(requested & keys[i]))
        return [documents[i] for i in order]

    # Learn aliases from the retrieved YAML, without a domain dictionary.
    aliases = {}
    for doc in documents:
        for key in _CAMEL.findall(doc):
            parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key).lower()
            if key.lower() in _GENERIC_KEYS:
                continue
            if key.lower() in terms or " " + parts + " " in " " + " ".join(words) + " ":
                aliases[key.lower()] = parts
    if not aliases or not terms & {"policy", "policies", "values", "field", "fields", "options", "valid"}:
        return documents

    def tier(i):
        lines = documents[i].casefold().splitlines()
        # Explanations often have a short heading and no literal assignment.
        if any(phrase in line and len(line) <= 80 for phrase in aliases.values() for line in lines):
            return 0
        return 1 if keys[i].intersection(aliases) else 2

    return [documents[i] for i in sorted(range(len(documents)), key=tier)]


def _get_ranker() -> Ranker:
    """
    Initialize FlashRank lazily using its default local ONNX cross-encoder.
    """
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing FlashRank Model (TinyBERT) locally...")
        try:
            # We use a specific cache directory to avoid permission issues in production
            candidate = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            candidate = Ranker()
        # FlashRank 0.2.10 creates a default session. Reopen the same local model
        # with bounded CPU parallelism and release temporary tensors after each call.
        try:
            model, = candidate.model_dir.glob("*.onnx")
            options = ort.SessionOptions()
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            options.intra_op_num_threads = 4
            candidate.session = ort.InferenceSession(str(model), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
        except Exception:
            logfire.warn("Keeping the default FlashRank session")
        _ranker = candidate
    return _ranker



def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Refines retrieval results by re-scoring documents against the query semantically.
    
    Why FlashRank? 
    Standard vector search (Cosine Similarity) is fast but mathematically "fuzzy."
    FlashRank uses a Cross-Encoder approach which is much more precise but usually slow.
    FlashRank solves this by using highly optimized, quantized ONNX models locally.
    """
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to FlashRank Cross-Encoder...")

    try:
        
        # FlashRank expects a list of dictionaries with 'id' and 'text'
        # Rank overlapping windows so long paragraphs/code do not hide evidence
        # beyond the reranker's token limit. Return original text, not snippets.
        passages = []
        owners = {}
        for doc_index, text in enumerate(documents):
            for offset in range(0, len(text), 850):
                passage_id = len(passages)
                owners[passage_id] = doc_index
                passages.append({"id": passage_id, "text": text[offset:offset + 1000]})
        request = RerankRequest(query=query, passages=passages)
        with _rank_lock:
            results = _get_ranker().rerank(request)
        ranked_ids = list(dict.fromkeys(owners[res['id']] for res in sorted(results, key=lambda r: r['score'], reverse=True)))
        # Fuse semantic reranking with lexical and original vector ranks. Exact
        # code fields should not disappear merely because a prose window scores well.
        tokenized = [re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower()) for text in documents]
        terms = set(re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", query.lower())) - {"what", "the", "is", "a", "in", "of", "does", "do", "how", "for"}
        average = sum(map(len, tokenized)) / max(len(tokenized), 1)
        frequencies = [Counter(tokens) for tokens in tokenized]
        lexical = []
        for i, counts in enumerate(frequencies):
            score = 0.0
            for term in terms:
                df = sum(term in c for c in frequencies)
                idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                tf = counts[term]
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(tokenized[i]) / max(average, 1)))
            lexical.append(score)
        lexical_ids = sorted(range(len(documents)), key=lambda i: lexical[i], reverse=True)
        fused = [0.0] * len(documents)
        for order in (ranked_ids, lexical_ids, list(range(len(documents)))):
            for rank, index in enumerate(order):
                fused[index] += 1 / (20 + rank + 1)
        best = sorted(range(len(documents)), key=lambda i: fused[i], reverse=True)
        reranked_docs = prioritize_field_evidence(query, [documents[i] for i in best])[:top_n]

        duration = time.time() - start_time
        top_score = results[0]['score'] if results else 'N/A'
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")
        
        return reranked_docs

    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed: {e}")
        # Fallback to the original Qdrant order to ensure the user still gets an answer
        return prioritize_field_evidence(query, documents)[:top_n]
