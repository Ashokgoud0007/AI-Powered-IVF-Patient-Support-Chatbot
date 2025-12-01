"""
Flask Web Application for RAG Chatbot
Modern UI with microphone support and speech-to-text
"""
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import json
from datetime import datetime
import os
from chatbot import RAGChatbot
import config

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'
CORS(app)

# Initialize chatbot
chatbot = RAGChatbot()

# Store conversations
conversations = {}


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat endpoint"""
    try:
        data = request.get_json()
        query = data.get('message', '').strip()
        lang = data.get('lang', None)
        
        if not query:
            return jsonify({'error': 'Message cannot be empty'}), 400
        
        # Get response from chatbot with sources
        response = chatbot.ask(
            query=query,
            top_k=config.TOP_K_RESULTS,
            use_hybrid=False,
            show_sources=True,  # Show sources
            target_lang=lang
        )
        
        # Format sources for display
        sources = []
        if response['sources']:
            for i, source in enumerate(response['sources'], 1):
                sources.append({
                    'id': i,
                    'question': source['question'],
                    'answer': source['answer'],
                    'similarity': round(source.get('similarity', 0), 3)
                })
        
        result = {
            'success': True,
            'answer': response['answer'],
            'timestamp': datetime.now().isoformat()
        }
        # include original answer when translated
        if 'original_answer' in response:
            result['original_answer'] = response['original_answer']
            result['lang'] = response.get('lang', None)

        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    """Return conversation history stored in RAGChatbot"""
    try:
        history = chatbot.get_conversation_history()
        return jsonify({'success': True, 'history': history})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    try:
        chatbot.clear_history()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history/delete', methods=['POST'])
def delete_history_item():
    try:
        data = request.get_json()
        index = int(data.get('index', -1))
        if index < 0:
            return jsonify({'success': False, 'error': 'Invalid index'}), 400

        history = chatbot.get_conversation_history()
        if index >= len(history):
            return jsonify({'success': False, 'error': 'Index out of range'}), 400

        # Remove item
        del chatbot.conversation_history[index]
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/newchat', methods=['POST'])
def new_chat():
    try:
        chatbot.clear_history()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/evaluate', methods=['GET'])
def run_evaluation():
    """Run a quick retrieval evaluation (small sample) and return metrics"""
    try:
        # Run a small evaluation to keep it responsive
        from evaluate_accuracy import ChatbotEvaluator
        evaluator = ChatbotEvaluator()
        metrics = evaluator.evaluate_retrieval(test_size=20)
        return jsonify({'success': True, 'metrics': metrics})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get frontend configuration"""
    return jsonify({
        'app_name': 'AI-Powered IVF Clinic Chatbot',
        'version': '1.0.0',
        'features': {
            'microphone': True,
            'dark_mode': True,
            'chat_history': True
        },
        'clinic_info': {
            'model': config.LLAMA_MODEL,
            'retrieval_method': 'RAG with Vector Search'
        }
    })


if __name__ == '__main__':
    app.run(
        host=config.APP_HOST,
        port=config.APP_PORT,
        debug=config.DEBUG,
        threaded=True
    )
