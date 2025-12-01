"""
Simple Keyword-Based Retrieval for IVF QA (No ML dependencies)
Fast and works without sentence-transformers or torch
"""
from typing import List, Dict, Optional
import psycopg2
from psycopg2.extras import RealDictCursor
import config
import re


class SimpleKeywordRetriever:
    """Simple keyword-based retrieval from IVF QA database"""
    
    def __init__(self, preload=True):
        print("Initializing Simple Keyword Retriever (no ML required)...")
        self.top_k = config.TOP_K_RESULTS
        self.tables = ['ivf_qa_1', 'ivf_qa_2']
        self.cache = []
        self.cache_loaded = False
        print("✓ Retriever initialized")
        
        # Preload data for faster responses
        if preload:
            print("Preloading IVF database for faster responses...")
            self.load_qa_data()
            print(f"✓ Ready! Loaded {len(self.cache)} Q&A pairs in memory")
    
    def get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=config.DB_CONFIG['host'],
            port=config.DB_CONFIG['port'],
            database=config.DB_CONFIG['database'],
            user=config.DB_CONFIG['user'],
            password=config.DB_CONFIG['password']
        )
    
    def load_qa_data(self):
        """Load QA pairs into memory for fast searching"""
        if self.cache_loaded:
            return
        
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            for table in self.tables:
                cursor.execute(f"SELECT id, question, answer FROM {table}")
                results = cursor.fetchall()
                
                for row in results:
                    # Pre-process for faster searching
                    self.cache.append({
                        'id': row['id'],
                        'question': row['question'],
                        'answer': row['answer'],
                        'source': table,
                        'question_lower': row['question'].lower(),
                        'answer_lower': row['answer'].lower()
                    })
            
            self.cache_loaded = True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            raise
        finally:
            cursor.close()
            conn.close()
    
    def calculate_match_score(self, query_lower: str, query_words: set, qa: Dict) -> float:
        """Calculate simple keyword match score (optimized)"""
        question_lower = qa['question_lower']
        answer_lower = qa['answer_lower']
        
        if len(query_words) == 0:
            return 0.0
        
        # Count matches in question and answer
        question_words = set(re.findall(r'\w+', question_lower))
        answer_words = set(re.findall(r'\w+', answer_lower))
        
        question_matches = len(query_words & question_words)
        answer_matches = len(query_words & answer_words)
        
        # Weight question matches higher than answer matches
        score = (question_matches * 3 + answer_matches) / (len(query_words) * 3)
        
        # Bonus for exact phrase matches
        if query_lower in question_lower:
            score += 0.5
        elif query_lower in answer_lower:
            score += 0.3
        
        return min(score, 1.0)  # Cap at 1.0
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """Search for relevant QA pairs (optimized)"""
        if top_k is None:
            top_k = self.top_k
        if similarity_threshold is None:
            similarity_threshold = 0.1  # Lower threshold for keyword matching
        
        # Load data if not loaded
        if not self.cache_loaded:
            self.load_qa_data()
        
        # Pre-process query once
        query_lower = query.lower()
        query_words = set(re.findall(r'\w+', query_lower))
        
        # Score all QA pairs
        scored_results = []
        for qa in self.cache:
            score = self.calculate_match_score(query_lower, query_words, qa)
            if score >= similarity_threshold:
                # Return clean results without internal fields
                scored_results.append({
                    'id': qa['id'],
                    'question': qa['question'],
                    'answer': qa['answer'],
                    'source': qa['source'],
                    'similarity': score
                })
        
        # Sort by score and return top-k
        scored_results.sort(key=lambda x: x['similarity'], reverse=True)
        return scored_results[:top_k]
    
    def search_by_keyword(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """Alias for search method"""
        return self.search(query, top_k)
    
    def hybrid_search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """Alias for search method"""
        return self.search(query, top_k)


# Compatibility wrapper
class VectorRetriever(SimpleKeywordRetriever):
    """Wrapper for backward compatibility"""
    pass


def main():
    """Test retrieval"""
    print("\n" + "="*70)
    print("Testing Simple Keyword Retrieval")
    print("="*70 + "\n")
    
    retriever = SimpleKeywordRetriever()
    
    test_queries = [
        "What is IVF treatment?",
        "How does egg retrieval work?",
        "feeling anxious about IVF",
        "What are success rates?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 70)
        
        results = retriever.search(query, top_k=3)
        
        if results:
            for i, doc in enumerate(results, 1):
                print(f"\n{i}. [Score: {doc['similarity']:.3f}] [{doc['source']}]")
                print(f"   Q: {doc['question'][:80]}...")
                print(f"   A: {doc['answer'][:100]}...")
        else:
            print("No results found")
        
        print()


if __name__ == "__main__":
    main()
