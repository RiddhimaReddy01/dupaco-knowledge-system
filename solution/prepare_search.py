"""Explicit, one-time model download. Runtime search itself stays offline."""
import os

if __name__ == '__main__':
    os.environ.pop('HF_HUB_OFFLINE', None)
    os.environ.pop('TRANSFORMERS_OFFLINE', None)
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from knowledge.search import MODEL, MODEL_REVISION
    SentenceTransformer(MODEL, device='cpu', revision=MODEL_REVISION,
                        model_kwargs={'use_safetensors': True})
    print(f'Ready for offline catalog search: {MODEL}')
    if os.environ.get('KNOWLEDGE_CATALOG_RERANK') == '1':
        ranker = os.environ.get('KNOWLEDGE_RERANK_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
        CrossEncoder(ranker, device='cpu')
        print(f'Ready for offline reranking: {ranker}')
