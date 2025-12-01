"""
Simple Ollama health-check and model test utility.

This script checks the configured `LLAMA_API_BASE` (from `config.py`) for
an HTTP connection and tries a small generate request to verify the model.

Usage:
    python ollama_healthcheck.py

"""
import requests
import config
import sys


def main():
    api_base = config.LLAMA_API_BASE.rstrip('/')
    models_url = f"{api_base}/api/models"
    generate_url = f"{api_base}/api/generate"

    print(f"Checking Ollama at: {api_base}")

    try:
        r = requests.get(models_url, timeout=5)
        if r.status_code == 200:
            print("✓ Ollama models endpoint reachable")
            try:
                models = r.json()
                print("Available models:")
                for m in models.get('models', []) if isinstance(models, dict) else models:
                    print(" -", m)
            except Exception:
                print(" - (Could not parse models response)")
        else:
            print(f"Models endpoint responded with status: {r.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"✗ Could not reach Ollama models endpoint: {e}")
        print("Make sure Ollama is running and LLAMA_API_BASE is correct in config.py")
        sys.exit(1)

    # Try a small generate request
    payload = {
        "model": config.LLAMA_MODEL,
        "prompt": "Hello",
        "options": {"num_predict": 64}
    }

    try:
        r = requests.post(generate_url, json=payload, timeout=15)
        if r.status_code == 200:
            print("✓ Generate endpoint OK - model responded")
            try:
                print("Response preview:", r.json())
            except Exception:
                print("Response received (non-json or empty)")
        else:
            print(f"Generate endpoint returned status: {r.status_code}")
            print(r.text)
    except requests.exceptions.RequestException as e:
        print(f"✗ Generate request failed: {e}")
        print("Check that the model name in config.LLAMA_MODEL is available in the server.")
        sys.exit(1)


if __name__ == '__main__':
    main()
