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
- `transformers` is pinned below v5 as well (Nov 2026): Gradio 4 imports
  `HfFolder` from `huggingface_hub`, which hub 1.0 removed, and
  transformers 5 requires hub >= 1 — the two cannot coexist. See
  requirements.txt.

## Run status (verified Nov 2026)

Verified headlessly: the `ChatBot` class was instantiated (GPT-2
downloaded from Hugging Face) and `generate_response()` was called
directly — the Gradio server was not launched. Real sample exchange
from that verification run:

> **User:** Tell me a one-sentence fun fact about the Moon.
> **AI:** A: I'm not sure what that means. I think it's a little bit of a
> joke. It's not like I've ever seen a Moon that's been in orbit for
> more than a few minutes. But I do think that it is a very interesting
> thing. And I don't think there's any reason why it shouldn't be. The
> Moon is very close to the Sun. So it has a lot of gravity. That's why
> we call it the "Moon." … "I think the moon is the most interesting
> object in the universe."

That is unedited base-GPT-2 output — coherent-ish rambling is what the
stock model produces; the project demonstrates the
load → generate → respond loop, not a tuned assistant.

Known limitation of the original code, observed during verification:
generation is capped at `max_length=200` tokens *including* the
accumulated chat history, so after a few long exchanges the history
overflows the cap and `generate_response` returns its "Error: Input
length of input_ids is …, but `max_length` is set to 200" message
(handled by the class's own try/except).

## Cleanup note

This repo previously also contained three banking-chatbot files: two were the
same Colab export under different names, and the third was a partial export
that started at cell [8] and referenced code that was never uploaded. They
were removed so the repo contains one complete, coherent program; the removed
files remain in the repo's git history.
