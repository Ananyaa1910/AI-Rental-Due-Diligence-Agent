# PakkaGhar — AI Rental Due-Diligence Agent

An AI-powered pre-signing due-diligence copilot for Indian rental real estate. Paste a specific listing or draft agreement, and PakkaGhar investigates it — verifying rent against market rates, flagging unusual clauses, checking entity reputation, and surfacing anything worth a human or lawyer's attention.

## What This Is

**A due-diligence tool for a specific listing you already have.** Not a property search or discovery platform — listing platforms (99acres, NoBroker, Magicbricks) already solve "what options exist." PakkaGhar solves "is *this specific deal* reasonable?"

### Honest Positioning

A sufficiently motivated user could manually paste a listing into a general chat assistant with search enabled and ask similar questions. This system's value is not doing something structurally impossible for a chat window — it's doing it *consistently* (same investigation discipline every time, not re-invented per prompt), with cost/iteration control, and as a deployed, immediately-usable product.

## What This Is NOT

- **Not a property search/browse/filter tool.** Listing discovery is out of scope.
- **Not legal advice.** Flags patterns worth a human/lawyer's attention; never asserts legal conclusions or cites statute sections.
- **Not a RAG system.** No ingested legal corpus, no vector store.

## Architecture

```
User Query → Pre-Layer (deterministic) → Agent Loop (Gemini + tools) ⇄ Tool Execution → Orchestrator → Verdict
```

- **Pre-Layer:** Regex extraction, affordability math, clause pattern matching. Always runs, no LLM.
- **Agent Loop:** Gemini with 5 tools bound via `bind_tools`. The model decides which tools to call (if any) based on findings, not input shape.
- **Orchestrator:** Plain LLM call, no tools. Stitches all findings into one structured verdict.
- **HITL Gate:** `post_verification_query` — the only approval-gated tool, fires as a last resort.
- **Iteration Cap:** Hard-enforced at the graph level (default: 5).

### Tools

| Tool | Purpose |
|---|---|
| `search_rent_comparables` | Verify quoted rent against current market (Tavily) |
| `search_entity_reputation` | Check broker/landlord/builder reputation (Tavily) |
| `check_rera_registration` | RERA registration lookup (local JSON) |
| `search_locality_info` | Area reputation/connectivity (Tavily) |
| `post_verification_query` | Community verification — HITL, mocked |

## Setup

```bash
# Clone and enter the project
cd pakkaghar

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY and TAVILY_API_KEY

# Run
streamlit run app.py
```

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `TAVILY_API_KEY` | Yes | Tavily search API key |
| `GEMINI_MODEL` | No | Model name (default: `gemini-2.0-flash`) |

> **Note:** `MAX_ITERATIONS`, `DEPOSIT_RATIO_FLAG_THRESHOLD`, and `LOCKIN_MONTHS_FLAG_THRESHOLD` are business-logic tuning knobs in `config.py`, not environment variables. Edit them directly in code.

## Project Structure

```
pakkaghar/
├── app.py                    # Streamlit UI
├── graph.py                  # LangGraph StateGraph wiring
├── state.py                  # Graph state definition
├── config.py                 # Configuration constants
├── nodes/                    # Graph node implementations
│   ├── pre_layer.py          # Deterministic pre-layer
│   ├── agent.py              # Gemini + bind_tools agent
│   └── orchestrator.py       # Final verdict synthesis
├── tools/                    # 5 tools for bind_tools
│   ├── rent_comparables.py
│   ├── entity_reputation.py
│   ├── rera_check.py
│   ├── locality_info.py
│   └── verification_query.py
├── pre_layer_functions/      # Deterministic extraction/checks
│   ├── extraction.py
│   ├── affordability.py
│   └── clause_check.py
├── data/
│   ├── clause_patterns.json
│   ├── rera_registry.json
│   └── sample_queries/       # 6 test fixtures
├── requirements.txt
├── .env.example
└── README.md
```

## License

This project is for educational and demonstration purposes.
