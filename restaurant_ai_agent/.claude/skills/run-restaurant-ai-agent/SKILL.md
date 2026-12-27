---
name: run-restaurant-ai-agent
description: Run, test, and evaluate the Restaurant AI Agent (LangGraph-based restaurant ordering system with retry logic and state management)
---

# Restaurant AI Agent — Run Skill

This skill drives the **Restaurant AI Agent**, a LangGraph-based restaurant ordering system with 4 nodes (`take_order` → `cook_order` → `serve_order` → `generate_bill`), shared state tracking, and retry logic.

**How it's driven:** Python CLI driver script (`.claude/skills/run-restaurant-ai-agent/driver.py`) — import-and-call smoke script, not a long-running server.

---

## Prerequisites

```bash
# Ubuntu/Debian
apt-get update && apt-get install -y python3 python3-venv

# Project dependencies (installed in .venv)
pip install -r requirements.txt
```

Dependencies: `langgraph>=1.0.0`, `langgraph-checkpoint>=3.0.0`, `typing-extensions>=4.16.0`

---

## Build

No build step — pure Python. Just ensure the virtual environment is active:

```bash
cd restaurant_ai_agent
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
```

---

## Run (Agent Path) — **Use This**

The driver script is the primary interface. Run it from the `restaurant_ai_agent` directory:

```bash
# Quick smoke test (valid + invalid order)
python .claude/skills/run-restaurant-ai-agent/driver.py test

# Run a specific order
python .claude/skills/run-restaurant-ai-agent/driver.py run --order pizza
python .claude/skills/run-restaurant-ai-agent/driver.py run --order burger --json

# Run full evaluation suite (149 tests)
python .claude/skills/run-restaurant-ai-agent/driver.py eval

# Run evaluation + benchmarks
python .claude/skills/run-restaurant-ai-agent/driver.py eval --bench

# Run example demos
python .claude/skills/run-restaurant-ai-agent/driver.py demo

# Display menu
python .claude/skills/run-restaurant-ai-agent/driver.py menu
```

**Exit codes:**
- `0` = success (order billed, or all tests passed)
- `1` = failure (order failed, or tests failed)

**JSON output** (`--json` flag on `run`): machine-readable final state with all fields.

---

## Run (Human Path)

Alternative direct invocations (what a human would run):

```bash
# Direct module usage
python -c "from restaurant_agent import run_restaurant_agent, print_order_summary; result = run_restaurant_agent('pizza'); print_order_summary(result)"

# Run example usage script
python example_usage.py

# Run evaluation suite directly
python eval_suite.py
```

These spawn no persistent process — they run and exit.

---

## Test

```bash
# Full test suite (149 tests)
python .claude/skills/run-restaurant-ai-agent/driver.py eval

# Quick smoke test
python .claude/skills/run-restaurant-ai-agent/driver.py test
```

---

## Direct Invocation (for PRs touching internals)

Most PRs will only need to call internal functions directly — no full graph execution needed:

```python
from restaurant_agent import (
    run_restaurant_agent,           # Full graph execution
    create_initial_state,           # Fresh state dict
    take_order, cook_order,         # Individual nodes
    serve_order, generate_bill,
    should_retry_take_order,        # Conditional edges
    should_retry_cook_order,
    should_retry_serve_order,
    MENU,                           # Menu dict (mutable)
    OrderStatus, CookingStatus, ServeStatus,  # Enums
)
```

**Bypass graph for unit testing a single node:**

```python
state = create_initial_state()
state["item_ordered"] = "pizza"
state["price_per_item"] = 12.99
state = cook_order(state)  # Test cooking logic in isolation
assert state["cooking_status"] in ("cooked", "damaged")
```

---

## Gotchas

| Issue | Workaround |
|-------|------------|
| **Menu quantities mutate globally** | `MENU` is a module-level dict. Tests that place orders reduce quantities. Reset with `for item in MENU: MENU[item]["quantity"] = 10` before test runs. |
| **Stochastic failures** | Cooking (70% success) and delivery (80% success) use `random.random()`. Run multiple iterations for reliable results — the eval suite runs 10–50 iterations per test. |
| **Re-cook on delivery failure** | `serve_order` resets `cook_order_retries = 0` and `cooking_status = PENDING` on failure, triggering a full re-cook. This is intentional. |
| **No async/await** | All nodes are sync. LangGraph runs them synchronously. No event loop needed. |
| **Global `_get_user_order_input` override** | `run_restaurant_agent()` monkey-patches this global for testing. Not thread-safe — don't run concurrent orders. |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: langgraph` | `pip install -r requirements.txt` (ensure venv active) |
| `ImportError: cannot import name 'StateGraph'` | Upgrade: `pip install --upgrade langgraph` |
| Tests pass but `eval_results.json` not found | The eval suite saves to absolute path `C:/Users/hermo/AI-Engineering/restaurant_ai_agent/eval_results.json`. Run from `restaurant_ai_agent` dir. |
| Smoke test exits with code 1 | Expected for invalid orders — that's the test. Check stdout for "PASS"/"FAIL". |
| Menu quantities don't reset between runs | `MENU` is global. Restart Python process or manually reset quantities. |