"""
End-to-End Evaluation for IVF Chatbot

This script runs the full RAG pipeline (retrieval + LLM) for a sample
of questions from the database and computes similarity metrics between the
generated answer and the ground-truth answer stored in the DB.

Metrics:
- Embedding cosine similarity (using sentence-transformers)
- Jaccard word overlap (simple lexical measure)

Usage:
    python evaluate_end_to_end.py --n 100

Notes:
- Requires DB access and that `chatbot.RAGChatbot` can initialize.
- If Ollama/OpenAI not available, the evaluator will still run and compare
  the fallback answers (database-based answers).
"""
from typing import List, Dict
import argparse
import statistics
from chatbot import RAGChatbot
import psycopg2
from psycopg2.extras import RealDictCursor
import config

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    _embed_model = SentenceTransformer(config.EMBEDDING_MODEL, cache_folder="./model_cache")
except Exception:
    _embed_model = None


def get_connection():
    return psycopg2.connect(
        host=config.DB_CONFIG['host'],
        port=config.DB_CONFIG['port'],
        database=config.DB_CONFIG['database'],
        user=config.DB_CONFIG['user'],
        password=config.DB_CONFIG['password']
    )


def sample_questions(n: int = 100) -> List[Dict]:
    conn = get_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    questions = []
    try:
        per_table = max(1, n // 2)
        for table in ['ivf_qa_1', 'ivf_qa_2']:
            cursor.execute(f"SELECT id, question, answer FROM {table} ORDER BY RANDOM() LIMIT {per_table}")
            questions.extend(cursor.fetchall())
    finally:
        cursor.close()
        conn.close()
    return questions


def jaccard(a: str, b: str) -> float:
    a_words = set(a.lower().split())
    b_words = set(b.lower().split())
    if not a_words or not b_words:
        return 0.0
    inter = a_words & b_words
    union = a_words | b_words
    return len(inter) / len(union)


def embed_cosine(a: str, b: str) -> float:
    if _embed_model is None:
        return 0.0
    embs = _embed_model.encode([a, b], convert_to_numpy=True)
    sim = float(cosine_similarity([embs[0]], [embs[1]])[0][0])
    return sim


def evaluate(n: int = 100):
    bot = RAGChatbot()
    questions = sample_questions(n)

    metrics = {
        'count': 0,
        'jaccard_scores': [],
        'embedding_scores': [],
        'no_response': 0
    }

    for qa in questions:
        q = qa['question']
        expected = qa['answer']

        res = bot.ask(q, top_k=config.TOP_K_RESULTS, show_sources=False)
        gen = res.get('answer', '')

        if not gen:
            metrics['no_response'] += 1
            continue

        metrics['count'] += 1
        metrics['jaccard_scores'].append(jaccard(expected, gen))
        metrics['embedding_scores'].append(embed_cosine(expected, gen))

    # Summarize
    print("\nEnd-to-End Evaluation Results")
    print("Total samples:", len(questions))
    print("Processed (with response):", metrics['count'])
    print("No response:", metrics['no_response'])

    if metrics['jaccard_scores']:
        print("Jaccard - mean: {:.3f}, median: {:.3f}, min: {:.3f}, max: {:.3f}".format(
            statistics.mean(metrics['jaccard_scores']),
            statistics.median(metrics['jaccard_scores']),
            min(metrics['jaccard_scores']),
            max(metrics['jaccard_scores'])
        ))

    if _embed_model and metrics['embedding_scores']:
        print("Embedding Cosine - mean: {:.3f}, median: {:.3f}, min: {:.3f}, max: {:.3f}".format(
            statistics.mean(metrics['embedding_scores']),
            statistics.median(metrics['embedding_scores']),
            min(metrics['embedding_scores']),
            max(metrics['embedding_scores'])
        ))
    elif not _embed_model:
        print("Embedding model not available; install sentence-transformers to compute embedding similarity.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=100, help='Number of samples')
    args = parser.parse_args()
    evaluate(n=args.n)
