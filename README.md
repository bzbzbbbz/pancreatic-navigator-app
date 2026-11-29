# Pancreatic Cancer Navigator: Claude Opus 5.5 without vs. with RAG

Two side-by-side chats with history. Both use Claude Opus 5.5 with the same instructions; the right
side also retrieves the most relevant of the 1,000 PLHH Navigator Q&A entries for each message
(bge-base-en-v1.5, int8 ONNX) and cites them like [Q30].

Hosted on Render (free plan, Docker). Settings are environment variables in the Render dashboard:

| Name | Default | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Claude API key. Server-side only. |
| `ACCESS_CODE` | empty | Visitors must enter this code. Empty = open to anyone. |
| `DAILY_BUDGET_USD` | 10 | Stops answering for the day once estimated spend hits this. |
| `RATE_LIMIT_PER_HOUR` | 30 | Messages per visitor IP per hour. |
| `EFFORT` | low | Opus effort: low / medium / high. |

Push to `main` and Render redeploys automatically.

Run locally: `pip install -r requirements.txt`, download `model_int8.onnx` and `tokenizer.json` from
https://huggingface.co/bzbzbbbz/bge-base-en-v1.5-int8-onnx into `model/`, put your settings in `.env`,
then `python server.py`.
