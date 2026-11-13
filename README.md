# AI-Chatbox

A GPT-2 chatbot with a Gradio web interface (`AI Chat box.py`). The bot keeps
the last few turns of conversation as context and generates replies with
temperature/top-k/top-p sampling.

## How to run

```bash
pip install -r requirements.txt
python "AI Chat box.py"
```

Notes:
- The GPT-2 model and tokenizer (~500 MB) are downloaded from Hugging Face on
  first run.
- `gradio` is pinned below v5 because the interface code uses the tuple-style
  chat history format that Gradio 5 removed.

## Cleanup note

This repo previously also contained three banking-chatbot files: two were the
same Colab export under different names, and the third was a partial export
that started at cell [8] and referenced code that was never uploaded. They
were removed so the repo contains one complete, coherent program; the removed
files remain in the repo's git history.
