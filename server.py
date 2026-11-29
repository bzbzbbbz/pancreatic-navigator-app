"""
Public comparison site: Claude Opus 5.5 without RAG vs. Claude Opus 5.5 with RAG over the
PLHH Pancreatic Cancer Navigator (1,000 Q&A). Two side-by-side chats with history.

The Anthropic API key stays on the server (read from the environment or a .env file next to
this script). It is never sent to the browser.

Protections for a public link (all configurable in .env):
  ACCESS_CODE         visitors must enter this code (leave empty to make the site open)
  DAILY_BUDGET_USD    stop answering for the day once estimated spend reaches this
  RATE_LIMIT_PER_HOUR messages per visitor IP per hour (one message = both panels)
  MAX_QUESTION_CHARS  longest message accepted

Run:  python server.py   ->  http://localhost:8010
"""
import asyncio, datetime, hmac, json, os, threading, time
from collections import defaultdict, deque
from pathlib import Path

import anthropic
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from embedder import Embedder

ROOT = Path(__file__).resolve().parent


def load_dotenv(path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv(ROOT / ".env")

MODEL = os.environ.get("MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("EFFORT", "low")            # low is plenty for short patient Q&A
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 8000))  # cap per answer (thinking + text)
ACCESS_CODE = os.environ.get("ACCESS_CODE", "")
DAILY_BUDGET_USD = float(os.environ.get("DAILY_BUDGET_USD", 10))
RATE_LIMIT_PER_HOUR = int(os.environ.get("RATE_LIMIT_PER_HOUR", 30))
MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", 2000))
MAX_HISTORY_MSGS = 12  # last 6 exchanges are sent back to the model

# Claude Opus 5.5 list prices, USD per million tokens (cache write = 1.25x input, 5-minute TTL)
PRICE = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}

EMB_ID = "BAAI/bge-base-en-v1.5 (int8 ONNX)"


def fetch_data():
    """The Q&A database is kept in a private Hugging Face repo, not in the public code repo.
    Download it on first start using HF_TOKEN (set as a hidden setting on the host)."""
    import urllib.request
    repo = os.environ.get("DATA_REPO", "bzbzbbbz/pancreatic-navigator-data")
    for name in ("qa.json", "embeddings_int8.npy"):
        dest = ROOT / "data" / name
        if dest.exists():
            continue
        dest.parent.mkdir(exist_ok=True)
        req = urllib.request.Request(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}",
                                     headers={"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
        print("downloaded", name)


fetch_data()
QA = json.loads((ROOT / "data/qa.json").read_text(encoding="utf-8"))
EMB = np.load(ROOT / "data/embeddings_int8.npy")
embedder = Embedder(os.environ.get("MODEL_DIR", ROOT / "model"))
client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or None)


def ensure_key():
    """If the key was added to .env after startup, pick it up without a restart."""
    global client
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                if key:
                    os.environ["ANTHROPIC_API_KEY"] = key
                    client = anthropic.AsyncAnthropic(api_key=key)
                    return True
    return False

SYSTEM_BASE = (
    "You are a careful medical information assistant for people with pancreatic cancer "
    "and their families. Answer in plain language, accurately and concisely (about 150 words "
    "or fewer). Do not invent statistics. Where appropriate, suggest discussing with the care team."
)
SYSTEM_RAG = SYSTEM_BASE + (
    "\n\nYou are given reference entries from the PLHH Pancreatic Cancer Navigator, a clinically "
    "reviewed Q&A database (based on NCCN, NCI, Pancreatic Cancer UK, ESMO and similar sources). "
    "Earlier turns of the conversation are included for context; reference entries are "
    "retrieved fresh for the latest question. Base your answer on these entries and cite the ones "
    "you use like [Q30]. If an entry notes a regional difference between guidelines, mention it. "
    "If the entries do not cover the question, say so briefly and answer cautiously."
)


# ---------------------------------------------------------------- spend + rate limiting
SPEND_FILE = ROOT / "spend.json"
_lock = threading.Lock()


def _today():
    return datetime.date.today().isoformat()


def _load_spend():
    try:
        return json.loads(SPEND_FILE.read_text())
    except Exception:
        return {}


spend = _load_spend()


def spent_today():
    return spend.get(_today(), {}).get("usd", 0.0)


def record_spend(usage):
    u = {
        "input": getattr(usage, "input_tokens", 0) or 0,
        "output": getattr(usage, "output_tokens", 0) or 0,
        "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }
    usd = sum(u[k] * PRICE[k] for k in u) / 1e6
    with _lock:
        day = spend.setdefault(_today(), {"usd": 0.0, "requests": 0})
        day["usd"] = round(day["usd"] + usd, 6)
        day["requests"] += 1
        SPEND_FILE.write_text(json.dumps(spend, indent=1))
    return usd, u


hits_by_ip = defaultdict(deque)


def client_ip(request: Request):
    # behind a tunnel or proxy the real visitor IP is in a forwarded header
    for h in ("cf-connecting-ip", "x-forwarded-for"):
        if request.headers.get(h):
            return request.headers[h].split(",")[0].strip()
    return request.client.host if request.client else "?"


def rate_limited(ip):
    now, q = time.time(), hits_by_ip[ip]
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= RATE_LIMIT_PER_HOUR:
        return True
    q.append(now)
    return False


# ---------------------------------------------------------------- RAG
def retrieve(query, k):
    q = embedder.embed([query], query=True)[0]
    scores = EMB @ q
    idx = np.argsort(-scores)[:k]
    return [dict(QA[i], score=round(float(scores[i]), 3)) for i in idx]


def clean_history(history):
    msgs = [{"role": m.role, "content": m.content[:4000]} for m in history
            if m.role in ("user", "assistant") and m.content.strip()]
    msgs = msgs[-MAX_HISTORY_MSGS:]
    while msgs and msgs[0]["role"] != "user":  # the API wants the first message from the user
        msgs.pop(0)
    return msgs


def retrieval_query(question, history):
    """Follow-ups ('what about side effects?') need earlier context to retrieve well."""
    prev = [m["content"] for m in history if m["role"] == "user"][-2:]
    return " ".join(prev + [question])


def rag_user_message(question, hits):
    ctx = "\n\n".join(
        f"[Q{h['id']}] ({h['topic']}) {h['question']}\n{h['answer']}\nSources: {h['sources']}"
        for h in hits)
    return f"Reference entries:\n\n{ctx}\n\n---\nQuestion: {question}"


# ---------------------------------------------------------------- API
app = FastAPI()


class Msg(BaseModel):
    role: str
    content: str


class Ask(BaseModel):
    question: str
    history: list[Msg] = []
    mode: str = "base"  # "base" | "rag"
    k: int = 5
    code: str = ""


def check_code(code):
    return not ACCESS_CODE or hmac.compare_digest(code.encode(), ACCESS_CODE.encode())


@app.post("/api/ask")
async def ask(req: Ask, request: Request):
    if not check_code(req.code):
        return JSONResponse({"error": "Wrong access code."}, status_code=401)
    question = req.question.strip()
    if not question or len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": f"Message must be 1–{MAX_QUESTION_CHARS} characters."}, status_code=400)
    if spent_today() >= DAILY_BUDGET_USD:
        return JSONResponse({"error": "Today's usage limit for this demo has been reached. Please try again tomorrow."},
                            status_code=429)
    # one visitor message = two requests (base + rag); count it once, on the base call
    if req.mode == "base" and rate_limited(client_ip(request)):
        return JSONResponse({"error": f"Limit of {RATE_LIMIT_PER_HOUR} messages per hour reached. Please wait a bit."},
                            status_code=429)

    history = clean_history(req.history)
    if req.mode == "rag":
        hits = await asyncio.to_thread(retrieve, retrieval_query(question, history), max(1, min(req.k, 10)))
        system, user_content = SYSTEM_RAG, rag_user_message(question, hits)
    else:
        hits, system, user_content = None, SYSTEM_BASE, question
    messages = history + [{"role": "user", "content": user_content}]

    async def stream():
        if not ensure_key():
            yield json.dumps({"type": "error", "message": "The site owner hasn't set an API key yet."}) + "\n"
            return
        if hits is not None:
            yield json.dumps({"type": "sources", "hits": hits}) + "\n"
        yield json.dumps({"type": "status", "text": "Thinking…"}) + "\n"
        t0 = time.time()
        try:
            async with client.beta.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=messages,
                output_config={"effort": EFFORT},
                cache_control={"type": "ephemeral"},     # caches long chat histories automatically
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                     # if Opus declines, Anthropic re-runs on a fallback model
            ) as s:
                async for text in s.text_stream:
                    yield json.dumps({"type": "token", "text": text}) + "\n"
                final = await s.get_final_message()
            usd, u = record_spend(final.usage)
            if final.stop_reason == "refusal":
                yield json.dumps({"type": "error", "message": "The model declined to answer this message."}) + "\n"
            yield json.dumps({"type": "done", "tokens": u["output"], "seconds": round(time.time() - t0, 2),
                              "prompt_tokens": u["input"] + u["cache_read"] + u["cache_write"],
                              "cost_usd": round(usd, 5), "model": final.model,
                              "truncated": final.stop_reason == "max_tokens"}) + "\n"
        except anthropic.AuthenticationError:
            yield json.dumps({"type": "error", "message": "Server API key is invalid."}) + "\n"
        except anthropic.RateLimitError:
            yield json.dumps({"type": "error", "message": "The API is busy (rate limited). Please retry in a minute."}) + "\n"
        except anthropic.APIStatusError as e:
            yield json.dumps({"type": "error", "message": f"API error {e.status_code}: {e.message}"}) + "\n"
        except anthropic.APIConnectionError:
            yield json.dumps({"type": "error", "message": "Couldn't reach the Anthropic API."}) + "\n"
        except Exception as e:  # never leave the visitor with a silently stopped answer
            print("Unexpected error:", repr(e))
            yield json.dumps({"type": "error", "message": "Something went wrong on the server."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/info")
def info():
    return {"llm": MODEL, "effort": EFFORT, "embedder": EMB_ID, "entries": len(QA),
            "needs_code": bool(ACCESS_CODE), "key_set": bool(os.environ.get("ANTHROPIC_API_KEY"))}


@app.post("/api/check_code")
async def check(req: Request):
    body = await req.json()
    return {"ok": check_code(str(body.get("code", "")))}


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8010))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n*** ANTHROPIC_API_KEY is not set. Put it in opus_site/.env\n")
    print(f"\nModel: {MODEL} (effort {EFFORT}) · budget ${DAILY_BUDGET_USD}/day · "
          f"access code {'ON' if ACCESS_CODE else 'OFF'}\nOpen http://localhost:{port}\n")
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port)
