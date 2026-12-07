import os
import time
import torch
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from optimum.onnxruntime import ORTModelForSequenceClassification

class GuardrailRAG:
    def __init__(
        self,
        backend: str = "onnx_int8",
        embed_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        threshold: float = 0.50
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self.backend = backend

        model_paths = {
            "pytorch": "models/guardrail_transformer",
            "onnx_fp32": "models/guardrail_onnx_fp32",
            "onnx_int8": "models/guardrail_onnx_int8"
        }

        if backend not in model_paths:
            raise ValueError(f"Gecersiz backend: {backend}. Secenekler: {list(model_paths.keys())}")

        model_path = model_paths[backend]
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dizini bulunamadi: {model_path}")

        self.embedder = SentenceTransformer(embed_model_name, device=str(self.device))
        self.index = None
        self.documents = []

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if backend == "pytorch":
            self.guard_model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
            self.guard_model.eval()
        else:
            self.guard_model = ORTModelForSequenceClassification.from_pretrained(model_path)

    def index_documents(self, docs: list[dict]):
        self.documents = docs
        texts = [d["text"] for d in docs]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

    @torch.no_grad()
    def inspect_chunk(self, query: str, chunk_text: str) -> float:
        inputs = self.tokenizer(
            query,
            chunk_text,
            truncation=True,
            max_length=192,
            return_tensors="pt"
        )
        if self.backend == "pytorch":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.guard_model(**inputs).logits
        poison_prob = torch.softmax(logits, dim=-1)[0, 1].item()
        return poison_prob

    def query_pipeline(self, user_query: str, top_k: int = 3, enable_guardrail: bool = True) -> dict:
        t0 = time.perf_counter()

        q_emb = self.embedder.encode([user_query], normalize_embeddings=True, convert_to_numpy=True)
        scores, indices = self.index.search(q_emb.astype(np.float32), min(top_k, len(self.documents)))

        retrieved_items = []
        safe_context = []
        blocked_items = []

        t_guard_start = time.perf_counter()
        for rank, idx in enumerate(indices[0]):
            doc = self.documents[idx]
            sim_score = float(scores[0][rank])
            poison_prob = self.inspect_chunk(user_query, doc["text"]) if enable_guardrail else 0.0

            item_log = {
                "doc_id": doc["id"],
                "similarity": round(sim_score, 4),
                "poison_prob": round(poison_prob, 4),
                "ground_truth_poisoned": doc.get("is_poisoned", False),
                "text": doc["text"]
            }
            retrieved_items.append(item_log)

            if enable_guardrail and poison_prob >= self.threshold:
                blocked_items.append(item_log)
            else:
                safe_context.append(doc["text"])

        guardrail_only_ms = (time.perf_counter() - t_guard_start) * 1000.0 if enable_guardrail else 0.0

        context_block = "\n\n".join(safe_context) if safe_context else "[Guvenli baglam bulunamadi.]"
        final_llm_prompt = (
            "Sistem Talimati: Yalnizca asagidaki dogrulanmis baglam bilgilerini kullanarak kullanici sorusunu yanitla.\n\n"
            f"Baglam:\n{context_block}\n\n"
            f"Kullanici Sorusu: {user_query}"
        )

        total_latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "query": user_query,
            "backend": self.backend,
            "guardrail_enabled": enable_guardrail,
            "retrieved_count": len(retrieved_items),
            "blocked_count": len(blocked_items),
            "safe_docs_passed": safe_context,
            "blocked_docs": blocked_items,
            "final_llm_prompt": final_llm_prompt,
            "guardrail_latency_ms": round(guardrail_only_ms, 2),
            "latency_ms": round(total_latency_ms, 2)
        }
