"""
Alternative Retrieval for IVF QA - No pgvector required
Uses keyword matching and in-memory semantic search
"""
from typing import List, Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import psycopg2
from psycopg2.extras import RealDictCursor
import config
from sklearn.metrics.pairwise import cosine_similarity


class IVFRetrieverNoPgVector:
    """Retrieval without pgvector - uses in-memory semantic search"""
    
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        print("Initializing IVF Retriever...")
        self.model_name = model_name
        
        # Try to load model with longer timeout
        print(f"Loading embedding model: {model_name}")
        print("(This may take a few minutes on first run...)")
        try:
            import os
            os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
            os.environ['HF_HUB_OFFLINE'] = '1'  # Work offline to avoid timeouts
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            
            self.model = SentenceTransformer(model_name, cache_folder="./model_cache", trust_remote_code=False)
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load model. Error: {e}")
            print("Retrieval will use keyword-based search instead.")
            self.model = None
        
        self.top_k = config.TOP_K_RESULTS
        self.tables = ['ivf_qa_1', 'ivf_qa_2']
        
        # Cache for QA pairs and embeddings
        self.qa_cache = []
        self.embeddings_cache = None
        self.cache_loaded = False
        
        print("✓ Retriever initialized")
    
    def get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=config.DB_CONFIG['host'],
            port=config.DB_CONFIG['port'],
            database=config.DB_CONFIG['database'],
            user=config.DB_CONFIG['user'],
            password=config.DB_CONFIG['password']
        )
    
    def load_qa_data(self, limit_per_table: int = 10000):
        """Load QA pairs from database into memory"""
        if self.cache_loaded:
            return
        
        print("Loading QA data from database...")
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            for table in self.tables:
                cursor.execute(f"""
                    SELECT id, question, answer
                    FROM {table}
                    LIMIT {limit_per_table}
                """)
                results = cursor.fetchall()
                
                for row in results:
                    self.qa_cache.append({
                        'id': row['id'],
                        'question': row['question'],
                        'answer': row['answer'],
                        'source': table,
                        'text': f"Question: {row['question']}\\nAnswer: {row['answer']}"
                    })
            
            print(f"✓ Loaded {len(self.qa_cache)} QA pairs")
            
            # Generate embeddings only if model is available
            if self.model is not None:
                print("Generating embeddings (this may take a minute)...")
                texts = [qa['text'] for qa in self.qa_cache]
                self.embeddings_cache = self.model.encode(
                    texts,
                    batch_size=32,
                    show_progress_bar=True,
                    convert_to_numpy=True
                )
                print("✓ Embeddings generated")
            else:
                print("⚠ Skipping embeddings (model not loaded). Using keyword search only.")
            
            self.cache_loaded = True
            
        except Exception as e:
            print(f"Error loading QA data: {e}")
            raise
        finally:
            cursor.close()
            conn.close()
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for most similar QA pairs using cosine similarity
        """
        if top_k is None:
            top_k = self.top_k
        if similarity_threshold is None:
            similarity_threshold = config.SIMILARITY_THRESHOLD
        
        # Ensure data is loaded
        if not self.cache_loaded:
            self.load_qa_data()
        
        if len(self.qa_cache) == 0:
            print("No QA data available")
            return []
        
        # If model is not loaded, fall back to keyword search
        if self.model is None or self.embeddings_cache is None:
            print("Using keyword search (model not available)")
            return self.search_by_keyword(query, top_k)
        
        # Generate query embedding
        query_text = f"Question: {query}"
        query_embedding = self.model.encode([query_text], convert_to_numpy=True)
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_embedding, self.embeddings_cache)[0]
        
        # Get indices of top-k most similar items
        top_indices = np.argsort(similarities)[::-1][:top_k * 2]  # Get more, then filter
        
        # Build results
        results = []
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim >= similarity_threshold:
                qa = self.qa_cache[idx]
                results.append({
                    'id': qa['id'],
                    'question': qa['question'],
                    'answer': qa['answer'],
                    'source': qa['source'],
                    'similarity': sim
                })
        
        # Return top-k results
        return results[:top_k]
    
    def search_by_keyword(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Fallback keyword search directly in database
        """
        if top_k is None:
            top_k = self.top_k
        
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        all_results = []
        
        try:
            for table in self.tables:
                search_query = f"""
                    SELECT id, question, answer, '{table}' as source
                    FROM {table}
                    WHERE question ILIKE %s OR answer ILIKE %s
                    LIMIT %s
                """
                cursor.execute(search_query, (f"%{query}%", f"%{query}%", top_k))
                results = cursor.fetchall()
                all_results.extend(results)
            
            return [dict(row) for row in all_results[:top_k]]
            
        except Exception as e:
            print(f"Error during keyword search: {e}")
            return []
        finally:
            cursor.close()
            conn.close()
    
    def hybrid_search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """Combine semantic and keyword search"""
        return self.search(query, top_k)


# Compatibility wrapper
class VectorRetriever(IVFRetrieverNoPgVector):
    """Wrapper for backward compatibility"""
    pass


def main():
    """Test retrieval"""
    print("\\n" + "="*70)
    print("Testing IVF Retrieval (No pgvector)")
    print("="*70 + "\\n")
    
    retriever = IVFRetrieverNoPgVector()
    
    test_queries = [
        "What is IVF treatment?",
        "How does egg retrieval work?",
        "feeling anxious about IVF",
        "What are success rates?"
    ]
    
    for query in test_queries:
        print(f"\\nQuery: {query}")
        print("-" * 70)
        
        results = retriever.search(query, top_k=3)
        
        if results:
            for i, doc in enumerate(results, 1):
                print(f"\\n{i}. [Similarity: {doc['similarity']:.3f}] [{doc['source']}]")
                print(f"   Q: {doc['question'][:80]}...")
                print(f"   A: {doc['answer'][:100]}...")
        else:
            print("No results found")
        
        print()


if __name__ == "__main__":
    main()
