# Multi-Model Cost Optimization Agent

A centralized LLM routing & cost-optimization gateway. Applications don't call
OpenAI/Anthropic/etc. directly — they call this service, which classifies the
query, picks the **cheapest viable model**, and returns a normalized response.

> Reduces inference spend by **40–70%** while preserving response quality, via
> tiered routing, semantic caching, and shadow downgrade tests.

---

## Architecture

```
   Application A ─┐
   Application B ─┼──►  POST /generate, /chat
   Application C ─┘            │
                               ▼
                  ┌────────────────────────────┐
                  │       FastAPI Gateway      │
                  └─────────────┬──────────────┘
                                ▼
                  ┌────────────────────────────┐
                  │      LangGraph Workflow    │
                  │  input → classifier →      │
                  │  cache → router → eval →   │
                  │  logging                   │
                  └─────────────┬──────────────┘
                                ▼
                  ┌────────────────────────────┐
                  │   LiteLLM provider layer   │
                  └──┬──────┬──────┬───────┬───┘
                     ▼      ▼      ▼       ▼
                  OpenAI Anthropic Groq  Mistral / OpenRouter / Ollama
```

- **Classifier** → buckets the query into `LOW | MEDIUM | HIGH | AGENTIC`.
- **Router** → picks the first viable candidate in the bucket's tier; retries
  on transient errors, fails over across providers, and drops to a cheaper
  fallback tier if the whole tier is down.
- **Semantic cache** → Redis + embedding similarity. Repeat / paraphrased
  queries skip the LLM entirely.
- **Shadow downgrade tests** → fire a cheaper model on a sampled fraction of
  traffic and score it against the production response. Powers the nightly
  routing-policy report.
- **Metrics** → Prometheus counters/histograms + a per-request row in
  Postgres for offline analysis.

---

## Project layout

```
multi-model-router/
├── app/
│   ├── api/             # FastAPI routes & schemas
│   ├── router/          # tier policy + execution engine (retries, failover)
│   ├── classifiers/     # rule-based + extension point
│   ├── providers/       # BaseLLMProvider + LiteLLM-backed implementation
│   ├── cache/           # Redis semantic cache + embeddings service
│   ├── evaluation/      # quality scoring + shadow downgrade tests
│   ├── orchestration/   # LangGraph workflow
│   ├── logging/         # structlog + Prometheus + Postgres metrics sink
│   ├── services/        # cost estimator
│   ├── sdk/             # internal Python SDK (remote + in-process)
│   ├── utils/
│   └── main.py          # FastAPI entrypoint
├── config/
│   ├── settings.py      # pydantic-settings, .env-driven
│   └── models.yaml      # model catalog + routing policy
├── tests/               # pytest suite + golden_dataset.json
├── scripts/             # init_db, nightly_log_analysis, smoke_test
├── examples/            # SDK + cURL + FastAPI integration examples
├── docker/Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick start

```bash
# 1. Configure secrets
cp .env.example .env
# ... fill in OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.

# 2. Bring up Redis + Postgres + the API
docker compose up --build

# 3. Smoke test
python -m scripts.smoke_test
```

The API will be live at `http://localhost:8000`. Visit
`http://localhost:8000/docs` for the interactive OpenAPI explorer.

### Local (no Docker)

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Redis + Postgres still needed; the simplest is `docker compose up redis postgres`
uvicorn app.main:app --reload
```

---

## API

### `POST /generate`

```json
{
  "query": "Why is the sky blue?",
  "temperature": 0.2,
  "max_tokens": null,
  "override_tier": null
}
```

Response:

```json
{
  "request_id": "a1b2c3d4...",
  "response": "...",
  "model_used": "claude-3-5-haiku-20241022",
  "provider": "anthropic",
  "tier": "medium",
  "complexity": "MEDIUM",
  "confidence": 0.62,
  "latency_ms": 1420,
  "estimated_cost": 0.0008,
  "cache_hit": false,
  "fallbacks_used": 0,
  "cache_similarity": null
}
```

### `POST /chat`

Same shape, but takes `messages: [{role, content}, ...]`.

### `GET /health`

Reports the status of each subsystem (catalog, cache).

### `GET /metrics`

Prometheus exposition format. Scrape it from your metrics stack.

---

## SDK

```python
from app.sdk import OptimizedLLM

llm = OptimizedLLM(base_url="http://router-api:8000")

r = llm.generate("Summarise the CAP theorem.")
print(r.response, r.model_used, r.tier, r.estimated_cost)

# In-process mode (skip the HTTP hop, run the graph locally):
llm = OptimizedLLM(in_process=True)
```

Async:

```python
r = await llm.agenerate("...")
r = await llm.achat([{"role": "user", "content": "..."}])
```

See [examples/](./examples/) for full SDK, cURL, and integration samples.

---

## Configuration

All knobs live in **two places**:

1. **`.env`** — secrets, infra URLs, feature flags. Never committed.
2. **`config/models.yaml`** — the model catalog, tier definitions, routing
   policy, and shadow-test pairs. Editing this file is enough to change
   routing — no code change required.

Add a new model? Drop one block under the relevant tier in `models.yaml`:

```yaml
tiers:
  medium:
    candidates:
      - name: my-internal-vllm
        provider: openai           # vLLM speaks OpenAI dialect
        model: openai/qwen-2-7b
        cost_per_1m_input: 0.0
        cost_per_1m_output: 0.0
        max_tokens: 4096
        timeout_s: 30
```

---

## Routing policy

| Complexity bucket | Tier      | Typical models           |
| ----------------- | --------- | ------------------------ |
| `LOW`             | `low`     | Llama-3-8B (Groq)        |
| `MEDIUM`          | `medium`  | Claude Haiku, GPT-4o-mini, Mistral Small |
| `HIGH`            | `high`    | GPT-4o, Claude Sonnet    |
| `AGENTIC`         | `agentic` | Claude Opus, GPT-4o      |

Per-call override:

```bash
curl -X POST localhost:8000/generate \
  -d '{"query":"...", "override_tier":"high"}'
```

Global fallback chain (when a whole tier dies): `medium → low`.

---

## Semantic cache

- Embeds the incoming query (default: `text-embedding-3-small`).
- Cosine-compares it against the last N stored entries (Redis-backed LRU).
- Returns the cached response if similarity ≥ `CACHE_SIMILARITY_THRESHOLD`
  (default `0.93`).
- Lookups and writes are best-effort — a cache outage **never** breaks a
  user request.

Disable with `CACHE_ENABLED=false`. Tune sensitivity with
`CACHE_SIMILARITY_THRESHOLD`.

---

## Shadow downgrade tests

When `SHADOW_ENABLED=true`, a sampled fraction (`SHADOW_SAMPLE_RATE`) of
high-tier responses is mirrored to a cheaper tier and scored against the
production response. Records land in `request_log.extra.shadow`.

The nightly job mines these:

```bash
python -m scripts.nightly_log_analysis
```

…and prints a JSON report identifying buckets that are safe to permanently
downgrade and buckets where a PEFT/LoRA fine-tune of the cheaper model
would likely pay off.

---

## Observability

- **Prometheus** at `GET /metrics`. Key series:
  - `router_requests_total{tier,model,provider,cache_hit}`
  - `router_request_latency_seconds`
  - `router_request_cost_usd_total`
  - `router_cache_hits_total` / `router_cache_misses_total`
  - `router_provider_errors_total`
- **Structured logs** via `structlog`. Console-rendered in dev, JSON in prod.
- **Postgres** `request_log` table — one row per routed request, used by the
  nightly analysis script.
- **Langfuse** — optional. Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`
  and add `langfuse` to requirements to enable trace forwarding.

---

## Testing

```bash
pip install -r requirements.txt
pytest
```

The default suite is **offline** — providers are stubbed so it runs without
API keys, Redis, or Postgres. To run the (optional) integration tests:

```bash
RUN_INTEGRATION=1 pytest -m integration
```

A small **golden dataset** lives at [`tests/golden_dataset.json`](tests/golden_dataset.json)
and is used to test classifier behaviour against hand-labelled samples.

---

## Roadmap (architecture-ready)

The pieces below are already wired into stable seams:

- **PEFT / LoRA fine-tuning** — `scripts/nightly_log_analysis.py` already
  identifies "needs-finetune" buckets.
- **RL-based routing** — `RoutingPolicy` is a single class; replace it with
  a learned policy that consumes the request log.
- **Budget-aware / user-tier routing** — extend `RoutingPolicy.tier_for(...)`
  to take a `RequestContext`.
- **Latency-aware ranking** — fold p95 latency from `request_log` into the
  candidate ordering inside `ProviderRegistry.candidates(tier)`.
- **Per-tenant cost prediction** — already partially available via the
  Prometheus counter `router_request_cost_usd_total{provider,tier,model}`.

---

## License

MIT.
