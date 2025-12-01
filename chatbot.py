"""
Chatbot Module
Integrates retrieval with Llama LLM for question answering
"""
from typing import List, Dict, Optional
import json
import os
import requests
from retrieval_keyword import VectorRetriever  # Using keyword-based retrieval
import config

# Optional translation and OpenAI fallback
try:
    from googletrans import Translator
    _translator = Translator()
except Exception:
    _translator = None


def translate_text(text: str, dest: str) -> str:
    """Translate text to destination language code (e.g., 'te' for Telugu).

    Falls back to returning original text if translator unavailable or on error.
    """
    if not dest or dest.lower() == 'en' or _translator is None:
        return text
    try:
        result = _translator.translate(text, dest=dest)
        return result.text
    except Exception:
        return text



class LlamaClient:
    """Client for Llama via Ollama API"""
    
    def __init__(
        self,
        model: str = config.LLAMA_MODEL,
        api_base: str = config.LLAMA_API_BASE,
        temperature: float = config.LLAMA_TEMPERATURE,
        max_tokens: int = config.LLAMA_MAX_TOKENS
    ):
        self.model = model
        self.api_base = api_base.rstrip('/')
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Warning flags to avoid repeated noisy logs during batch operations
        self._warned_ollama = False
        self._warned_openai_missing = False
    
    def generate(self, prompt: str, stream: bool = False) -> str:
        """Generate response from Llama model"""
        url = f"{self.api_base}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
            
            if stream:
                # Handle streaming response
                full_response = ""
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        if 'response' in data:
                            full_response += data['response']
                return full_response
            else:
                # Handle non-streaming response
                result = response.json()
                return result.get('response', '')
        except requests.exceptions.ConnectionError:
                # Ollama is not running; use DB-only fallback and warn once
                if not self._warned_ollama:
                    print("⚠ Ollama not running and no remote LLM configured. Using DB fallback (printed once).")
                    self._warned_ollama = True
                return None
        except Exception as e:
            print(f"Error generating response: {e}")
            return None  # Signal to use fallback
    
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """Chat interface for Llama"""
        url = f"{self.api_base}/api/chat"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            }
        }
        
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            return result.get('message', {}).get('content', '')
        except Exception as e:
            print(f"Error in chat: {e}")
            return f"Error: Unable to get chat response. {str(e)}"


class RAGChatbot:
    """RAG-based chatbot using retrieval and Llama"""
    
    def __init__(self):
        self.retriever = VectorRetriever()
        self.llm = LlamaClient()
        self.conversation_history = []
    
    def build_prompt(self, query: str, context: str) -> str:
        """Build prompt for LLM with retrieved context"""
        prompt = f"""You are an AI assistant for an IVF (In Vitro Fertilization) clinic, specialized in fertility treatments and reproductive health. A patient has asked: "{query}"

I have retrieved the following relevant Q&A pairs from our clinic's knowledge base:

{context}

Your task is to provide a comprehensive, accurate, and compassionate answer based on the retrieved information.

Instructions:
1. **Analyze the question carefully** - Understand what the patient is truly asking
2. **Use the retrieved Q&A pairs** as your primary knowledge source
3. **Synthesize information** from multiple Q&A pairs when relevant
4. **Generate a response that is**:
   - Clear, warm, and patient-friendly
   - Medically accurate and up-to-date
   - Written in simple, jargon-free language (explain medical terms when used)
   - Empathetic and supportive in tone
   - Directly addressing the patient's concern
   - Structured logically with proper flow
5. **If information is limited**, acknowledge this professionally and provide the best answer with available data
6. **Do NOT mention** "database", "retrieved pairs", or "sources" in your answer
7. **Maintain a professional yet compassionate tone** - remember patients may be anxious
8. **For medical advice**, always remind patients to consult with their doctor for personalized guidance

Now, generate a helpful answer for the patient:

Answer:"""
        return prompt
    
    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_hybrid: bool = False,
        show_sources: bool = False,
        target_lang: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Ask a question and get an answer using RAG
        
        Args:
            query: User's question
            top_k: Number of context documents to retrieve
            use_hybrid: Whether to use hybrid search
            show_sources: Whether to include sources in response
        
        Returns:
            Dictionary containing answer and optionally sources
        """
        # Detect language request inside query (e.g., "in telugu") and strip it
        detected_lang = None
        q_lower = query.lower()
        # Simple language hints
        lang_map = {'telugu': 'te', 'hindi': 'hi', 'english': 'en'}
        for hint, code in lang_map.items():
            if hint in q_lower:
                detected_lang = code
                # remove the hint phrase to avoid polluting retrieval
                query = query.replace(hint, '')
                break

        # If explicit target passed, override detected
        if target_lang:
            detected_lang = target_lang

        # Retrieve relevant documents
        if use_hybrid:
            documents = self.retriever.hybrid_search(query, top_k=top_k)
        else:
            documents = self.retriever.search(query, top_k=top_k)
        
        # Format context - clean Q&A format for better AI understanding
        context_parts = []
        if documents:
            for i, doc in enumerate(documents, 1):
                context_parts.append(f"Q&A Pair {i}:")
                context_parts.append(f"Question: {doc['question']}")
                context_parts.append(f"Answer: {doc['answer']}")
                context_parts.append(f"Relevance: {doc.get('similarity', 0):.1%}\n")
        
        if not context_parts:
            context = "No directly relevant Q&A pairs found in the database for this query."
        else:
            context = "\n".join(context_parts)
        
        # Build prompt
        prompt = self.build_prompt(query, context)
        
        # Generate answer
        answer = self.llm.generate(prompt)
        
        # Fallback mode if Ollama not available
        if answer is None and documents:
            # Use the best matching answer directly
            answer = f"Based on our IVF clinic database:\n\n{documents[0]['answer']}"
            if len(documents) > 1:
                answer += f"\n\nRelated information: {documents[1]['answer'][:200]}..."
        elif answer is None:
            answer = "I apologize, but I couldn't find relevant information in our database. Please try rephrasing your question or contact our clinic directly for assistance."
        
        # Store in conversation history
        self.conversation_history.append({
            'query': query,
            'answer': answer,
            'sources': documents if show_sources else []
        })
        # Translate if needed
        final_lang = detected_lang
        if final_lang and final_lang != 'en':
            translated = translate_text(answer, dest=final_lang)
            # store translation alongside original
            self.conversation_history[-1]['translated_answer'] = translated
            return {
                'query': query,
                'answer': translated,
                'original_answer': answer,
                'sources': documents if show_sources else [],
                'num_sources': len(documents),
                'lang': final_lang
            }

        return {
            'query': query,
            'answer': answer,
            'sources': documents if show_sources else [],
            'num_sources': len(documents)
        }
    
    def chat_interactive(self):
        """Interactive chat session"""
        print("RAG Chatbot Interactive Session")
        print("=" * 60)
        print("Ask questions about fertility treatments and IVF.")
        print("Type 'quit' or 'exit' to end the session.\n")
        
        while True:
            try:
                query = input("You: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Thank you for using the chatbot. Goodbye!")
                    break
                
                if not query:
                    continue
                
                print("\nThinking...\n")
                
                # Get response (without sources)
                response = self.ask(query, show_sources=False)
                
                # Display answer only
                print(f"Assistant: {response['answer']}\n")
                print("-" * 60 + "\n")
                
            except KeyboardInterrupt:
                print("\n\nSession interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history"""
        return self.conversation_history
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []


def main():
    """Main execution function"""
    print("Initializing RAG Chatbot...\n")
    
    # Initialize chatbot
    chatbot = RAGChatbot()
    
    # Test with sample questions
    test_queries = [
        "What is IVF treatment?",
        "How does egg retrieval work?",
        "What are the success rates of IVF?"
    ]
    
    print("Testing with sample questions:\n")
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Q: {query}")
        print(f"{'='*60}")
        
        response = chatbot.ask(query, top_k=3)
        
        print(f"\nA: {response['answer']}\n")
        print("-" * 60)
    
    # Start interactive session
    print("\n\nStarting interactive session...\n")
    chatbot.chat_interactive()


if __name__ == "__main__":
    main()
