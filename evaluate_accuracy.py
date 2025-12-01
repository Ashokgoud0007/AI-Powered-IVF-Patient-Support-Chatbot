"""
IVF Chatbot Accuracy Evaluation
Measures retrieval quality and relevance of answers
"""
import random
from typing import List, Dict, Tuple
from retrieval_keyword import SimpleKeywordRetriever
import config
import psycopg2
from psycopg2.extras import RealDictCursor


class ChatbotEvaluator:
    """Evaluate chatbot retrieval accuracy"""
    
    def __init__(self):
        self.retriever = SimpleKeywordRetriever(preload=True)
        self.results = []
    
    def get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=config.DB_CONFIG['host'],
            port=config.DB_CONFIG['port'],
            database=config.DB_CONFIG['database'],
            user=config.DB_CONFIG['user'],
            password=config.DB_CONFIG['password']
        )
    
    def get_random_questions(self, n: int = 100) -> List[Dict]:
        """Get random questions from database for testing"""
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        questions = []
        try:
            # Get from both tables
            for table in ['ivf_qa_1', 'ivf_qa_2']:
                cursor.execute(f"""
                    SELECT id, question, answer
                    FROM {table}
                    ORDER BY RANDOM()
                    LIMIT {n // 2}
                """)
                questions.extend(cursor.fetchall())
        finally:
            cursor.close()
            conn.close()
        
        return questions
    
    def calculate_exact_match(self, query_id: int, results: List[Dict]) -> bool:
        """Check if exact question ID is in top results"""
        if not results:
            return False
        return any(r['id'] == query_id for r in results)
    
    def calculate_answer_overlap(self, expected_answer: str, retrieved_answer: str) -> float:
        """Calculate word overlap between expected and retrieved answer"""
        expected_words = set(expected_answer.lower().split())
        retrieved_words = set(retrieved_answer.lower().split())
        
        if not expected_words or not retrieved_words:
            return 0.0
        
        intersection = expected_words & retrieved_words
        union = expected_words | retrieved_words
        
        # Jaccard similarity
        return len(intersection) / len(union) if union else 0.0
    
    def evaluate_retrieval(self, test_size: int = 100) -> Dict:
        """
        Evaluate retrieval accuracy
        
        Returns:
            Dict with accuracy metrics
        """
        print(f"\n{'='*70}")
        print(f"EVALUATING CHATBOT ACCURACY")
        print(f"{'='*70}\n")
        
        print(f"Getting {test_size} random test questions...")
        test_questions = self.get_random_questions(test_size)
        
        print(f"Testing retrieval on {len(test_questions)} questions...\n")
        
        metrics = {
            'total_queries': len(test_questions),
            'exact_match_top1': 0,
            'exact_match_top3': 0,
            'exact_match_top5': 0,
            'avg_top1_similarity': 0.0,
            'avg_answer_overlap': 0.0,
            'no_results': 0,
            'similarity_scores': []
        }
        
        for i, qa in enumerate(test_questions, 1):
            query = qa['question']
            expected_id = qa['id']
            expected_answer = qa['answer']
            
            # Retrieve results
            results = self.retriever.search(query, top_k=5)
            
            if not results:
                metrics['no_results'] += 1
                continue
            
            # Check exact match at different positions
            if results[0]['id'] == expected_id:
                metrics['exact_match_top1'] += 1
            
            if any(r['id'] == expected_id for r in results[:3]):
                metrics['exact_match_top3'] += 1
            
            if any(r['id'] == expected_id for r in results[:5]):
                metrics['exact_match_top5'] += 1
            
            # Track similarity scores
            top1_sim = results[0].get('similarity', 0.0)
            metrics['similarity_scores'].append(top1_sim)
            
            # Calculate answer overlap with top result
            answer_overlap = self.calculate_answer_overlap(
                expected_answer, 
                results[0]['answer']
            )
            metrics['avg_answer_overlap'] += answer_overlap
            
            # Progress indicator
            if i % 20 == 0:
                print(f"  Processed {i}/{len(test_questions)} queries...")
        
        # Calculate averages
        if metrics['similarity_scores']:
            metrics['avg_top1_similarity'] = sum(metrics['similarity_scores']) / len(metrics['similarity_scores'])
        
        if metrics['total_queries'] > 0:
            metrics['avg_answer_overlap'] /= metrics['total_queries']
        
        return metrics
    
    def print_report(self, metrics: Dict):
        """Print detailed accuracy report"""
        total = metrics['total_queries']
        
        print(f"\n{'='*70}")
        print(f"ACCURACY REPORT")
        print(f"{'='*70}\n")
        
        print(f"Dataset Size: {total} test queries\n")
        
        print("RETRIEVAL ACCURACY:")
        print(f"  Top-1 Exact Match: {metrics['exact_match_top1']}/{total} "
              f"({metrics['exact_match_top1']/total*100:.1f}%)")
        print(f"  Top-3 Exact Match: {metrics['exact_match_top3']}/{total} "
              f"({metrics['exact_match_top3']/total*100:.1f}%)")
        print(f"  Top-5 Exact Match: {metrics['exact_match_top5']}/{total} "
              f"({metrics['exact_match_top5']/total*100:.1f}%)")
        
        print(f"\nSIMILARITY METRICS:")
        print(f"  Avg Top-1 Similarity Score: {metrics['avg_top1_similarity']:.3f}")
        print(f"  Avg Answer Overlap (Jaccard): {metrics['avg_answer_overlap']:.3f}")
        
        print(f"\nRETRIEVAL COVERAGE:")
        print(f"  Queries with Results: {total - metrics['no_results']}/{total} "
              f"({(total-metrics['no_results'])/total*100:.1f}%)")
        print(f"  Queries with No Results: {metrics['no_results']}/{total}")
        
        # Similarity distribution
        if metrics['similarity_scores']:
            scores = metrics['similarity_scores']
            print(f"\nSIMILARITY SCORE DISTRIBUTION:")
            print(f"  Min: {min(scores):.3f}")
            print(f"  Max: {max(scores):.3f}")
            print(f"  Median: {sorted(scores)[len(scores)//2]:.3f}")
            
            # Score ranges
            high = sum(1 for s in scores if s >= 0.8)
            medium = sum(1 for s in scores if 0.5 <= s < 0.8)
            low = sum(1 for s in scores if s < 0.5)
            
            print(f"\n  High Similarity (≥0.8): {high} ({high/len(scores)*100:.1f}%)")
            print(f"  Medium Similarity (0.5-0.8): {medium} ({medium/len(scores)*100:.1f}%)")
            print(f"  Low Similarity (<0.5): {low} ({low/len(scores)*100:.1f}%)")
        
        print(f"\n{'='*70}\n")
        
        # Overall assessment
        accuracy = metrics['exact_match_top3'] / total * 100
        
        print("OVERALL ASSESSMENT:")
        if accuracy >= 80:
            print(f"  ✓ EXCELLENT - {accuracy:.1f}% accuracy in top-3 results")
        elif accuracy >= 60:
            print(f"  ✓ GOOD - {accuracy:.1f}% accuracy in top-3 results")
        elif accuracy >= 40:
            print(f"  ⚠ FAIR - {accuracy:.1f}% accuracy in top-3 results")
        else:
            print(f"  ⚠ NEEDS IMPROVEMENT - {accuracy:.1f}% accuracy in top-3 results")
        
        print(f"\n{'='*70}\n")
    
    def test_sample_queries(self):
        """Test on common IVF queries"""
        print(f"\n{'='*70}")
        print(f"SAMPLE QUERY TESTING")
        print(f"{'='*70}\n")
        
        sample_queries = [
            "What is IVF?",
            "How much does IVF cost?",
            "What are IVF success rates?",
            "How long does IVF take?",
            "Is IVF painful?",
            "What are side effects of IVF?",
            "When should I consider IVF?",
            "How to prepare for IVF?",
            "What happens during egg retrieval?",
            "How many embryos are transferred?"
        ]
        
        for query in sample_queries:
            print(f"\nQuery: '{query}'")
            print("-" * 70)
            
            results = self.retriever.search(query, top_k=3)
            
            if results:
                for i, doc in enumerate(results, 1):
                    print(f"\n  {i}. [Score: {doc['similarity']:.3f}]")
                    print(f"     Q: {doc['question'][:70]}...")
                    print(f"     A: {doc['answer'][:100]}...")
            else:
                print("  No results found")
        
        print(f"\n{'='*70}\n")


def main():
    """Run complete evaluation"""
    evaluator = ChatbotEvaluator()
    
    # Run quantitative evaluation
    metrics = evaluator.evaluate_retrieval(test_size=100)
    evaluator.print_report(metrics)
    
    # Run qualitative evaluation
    evaluator.test_sample_queries()


if __name__ == "__main__":
    main()
