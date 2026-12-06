# Failed Transfer Agent — a hand-written agentic loop with Groq

A small Python agent that investigates a failed bank transfer using Groq's
`openai/gpt-oss-120b`. There is **no agent framework**: no LangChain, no
LlamaIndex, no Agents SDK. The loop is a plain `while` in `agent.py`, and the
tools are ordinary Python functions.

It exists to make the moving parts visible:

```text
                 ┌─────────────────────────────────────────────┐
   task ────────►│  messages = [system, user]                  │
                 │                                             │
                 │  THINK    model(messages, tools)            │
                 │             │                               │
                 │             ├── no tool calls ──► FINAL     │
                 │             ▼                               │
                 │  ACT      execute each tool call            │
                 │             │                               │
                 │             ▼                               │
                 │  OBSERVE  append tool results to messages   │
                 │             │                               │
                 │             └──────── repeat ───────────────┘
                 │
                 │  stops on: answer, step/token limit,
                 │            repeated failures, loop, API error
                 └──────────────────────────────────────────────┘
```

The interesting part is not the banking data. It is that the **model decides
which tool to call next**, and the program only supplies the loop, the tools,
and the safety limits.

---

## 1. The scenario

A customer reports that transfer `TXN-10045` failed, yet the money left their
account. The record says:

```text
status: FAILED
failure_code: GATEWAY_TIMEOUT
```

That is a classic trap. A timeout means *we stopped waiting*; it does not mean
the payment did not happen. The mock data hides the truth in three places:

| Source | What it says |
|---|---|
| Transfer DB | `FAILED` / `GATEWAY_TIMEOUT` |
| Logs | Gateway request `gw_req_7f31` sent; read timeout after 30s; marked FAILED with no reconciliation |
| Gateway | `SETTLED` at 14:02:19, reference `gw_pay_9c2a` |
| Ledger | Debit and credit both posted at 14:02:20 |

So the correct conclusion is: **the payment succeeded; do not retry; reconcile
the status**. The agent must discover that by calling tools, not by trusting the
first record. `retry_transfer` is available and deliberately tempting; it is
also hard-blocked when the gateway says `SETTLED` or the ledger has entries.

Everything is in-memory mock data. No real bank, no real money.

---

## 2. Files

```text
agent.py              the agent, tools, mock data, and CLI (~650 lines, one file)
requirements.txt      openai (used only as the HTTP client)
.env.example          key/model template
traces/settled.txt    real live run: correct investigation
traces/unknown.txt    real live run: tool-error recovery
archive/              docs from an earlier, superseded two-tool draft
```

`agent.py` is organized top to bottom:

1. Configuration and system prompt
2. Mock data
3. Tool functions + JSON schemas
4. Tool dispatch/error handling
5. Model call with retries
6. **`run_agent()` — the agentic loop**
7. CLI

---

## 3. Setup

Requires Python 3.10+ and a free Groq account.

```bash
cd groq-transfer-agent

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GROQ_API_KEY="gsk_your_key_here"
```

Get a key at <https://console.groq.com/keys>. `openai/gpt-oss-120b` is on the
free tier, subject to rate limits.

PowerShell:

```powershell
$env:GROQ_API_KEY = "gsk_your_key_here"
```

The script reads the key from the environment only. Do not hardcode it or commit
a `.env` file (both are covered by `.gitignore` / `.env.example`).

---

## 4. Run

```bash
python agent.py                  # timeout-but-settled investigation
python agent.py --case unknown   # missing transfer -> tool error -> recovery
python agent.py --quiet          # final answer only
python agent.py --max-steps 3    # see the step limit fire
python agent.py --budget 1500    # see the token budget fire
```

Options:

```text
--case {settled,unknown}   mock scenario (default: settled)
--max-steps N              model turns allowed (default: 8)
--budget N                 total token budget (default: 30000)
--quiet                    suppress the trace
```

The process exits `0` for a normal finish and `1` if the API itself failed.

---

## 5. The loop

This is the whole idea, simplified from `run_agent()`:

```python
while steps < max_steps:
    response = call_model(client, messages)      # THINK
    message = response.choices[0].message
    messages.append(message_as_dict(message))    # keep exact history

    if not message.tool_calls:                   # natural stop
        return message.content

    for call in message.tool_calls:              # ACT
        result, is_error = execute_tool(
            call.function.name, call.function.arguments
        )
        messages.append({                        # OBSERVE
            "role": "tool",
            "tool_call_id": call.id,
            "content": result,
        })
    # loop back; the model now sees the observations
```

Three details make native tool calling work:

1. **Schemas are sent with every request.** `TOOLS` contains OpenAI-style
   `{"type": "function", "function": {...}}` definitions.
2. **The assistant turn is appended unchanged**, including `tool_calls` and their
   `id`s. Dropping or rewriting this breaks the conversation.
3. **Each result is a `role: "tool"` message** whose `tool_call_id` matches the
   call. The model uses that pairing to know what it observed.

The agent never parses prose to decide what happened. Tool results are JSON
strings in the message history; the model interprets them.

### Why `openai` is not a framework

The `openai` package is used only to POST to
`https://api.groq.com/openai/v1/chat/completions`. Groq implements the
OpenAI-compatible API, so the SDK works unchanged. There is no planner,
executor, memory module, or graph. If you prefer, the same loop can be written
with `requests` and about 10 extra lines.

---

## 6. Tools

| Tool | Purpose | Side effects |
|---|---|---|
| `get_transfer` | Transfer record, status, failure code | none |
| `get_logs` | Timestamped app/gateway-client logs | none |
| `get_gateway_status` | Gateway's authoritative status | none |
| `get_ledger_entries` | Posted debit/credit entries | none |
| `retry_transfer` | Resubmit a failed transfer | **sensitive**; guarded |

`retry_transfer` refuses unless all checks pass:

- transfer exists and is `FAILED`
- gateway does **not** report `SETTLED`
- ledger has **no** entries
- no retry was already submitted
- a reason of at least 10 characters is supplied

This is defense in depth: the system prompt tells the model not to retry a
settled payment, but the tool enforces it even if the model ignores the prompt.
Prompt rules are guidance; code is the control.

Adding a tool takes three small edits:

1. Write a Python function returning a JSON-serializable dict.
2. Add its schema to `TOOLS`.
3. Add it to `HANDLERS`.

---

## 7. Termination conditions

An agent needs more than "stop when the model says stop."

| Condition | Trigger | `termination` |
|---|---|---|
| Natural finish | Response has no tool calls | `finished` |
| Step limit | `steps == max_steps` | `max_steps` |
| Token budget | Cumulative `total_tokens >= budget` | `token_budget` |
| Error storm | 3 consecutive failed tool calls | `tool_errors` |
| Loop detector | Same tool + identical arguments called twice | `repeated_tool_call` |
| Truncated turn | `finish_reason == "length"` | `max_completion_tokens` |
| API failure | Auth/network/API error after retries | `api_error` |

The token budget matters with reasoning models: reasoning tokens count toward
`usage.total_tokens`. A run of this demo uses roughly 2,000–5,000 tokens.

---

## 8. Error handling

Failures are treated as **observations**, not crashes. The model gets a JSON
error and can adapt.

| Failure | Handling |
|---|---|
| HTTP 429, timeout, connection error, 5xx | Retry 3 times with 2s, 4s backoff |
| Invalid API key (401) | Stop immediately with a clear message |
| Tool arguments are not valid JSON | `INVALID_ARGUMENTS` tool result |
| Unknown tool name | `UNKNOWN_TOOL` + list of valid tools |
| Missing/wrong arguments | `TypeError` caught → `INVALID_ARGUMENTS` |
| Missing transfer | `ToolError` → `TRANSFER_NOT_FOUND` |
| Tool code throws | `TOOL_CRASH` result; loop continues |
| Sensitive action unsafe | `RETRY_BLOCKED` result with the reason |
| Repeated identical call | Stop the run (prevents infinite loops) |

`execute_tool()` never propagates exceptions into the loop. This is deliberate:
one bad tool call should not destroy the investigation.

---

## 9. Real execution trace (condensed)

From [`traces/settled.txt`](traces/settled.txt), using the live Groq API:

```text
── STEP 1/8 ────────────────────────────────────────────────
  [usage] 617 tokens this turn | 617/30,000 total
  [tool call] get_transfer({"transfer_id":"TXN-10045"})
  [result] {"ok": true, ... "status": "FAILED", "failure_code": "GATEWAY_TIMEOUT" ...}

── STEP 2/8 ────────────────────────────────────────────────
  [tool call] get_logs({"transfer_id":"TXN-10045"})
  [result] {"ok": true, ... "Upstream read timeout after 30s (gw_req_7f31)." ...}

── STEP 3/8 ────────────────────────────────────────────────
  [tool call] get_gateway_status({"transfer_id":"TXN-10045"})
  [result] {"ok": true, ... "status": "SETTLED", "gateway_reference": "gw_pay_9c2a" ...}

── STEP 4/8 ────────────────────────────────────────────────
  [tool call] get_ledger_entries({"transfer_id":"TXN-10045"})
  [result] {"ok": true, ... "count": 2 ...}

── STEP 5/8 ────────────────────────────────────────────────
  [assistant] **Root cause** The timeout was a false negative; the gateway
  reports SETTLED and the ledger already contains the debit and credit...
  [usage] 1,564 tokens this turn | 4,958/30,000 total

========================================================================
 FINAL ANSWER
========================================================================
... No retry is needed (and must not be performed) because the gateway
reports SETTLED and the ledger already contains the entries. ...
========================================================================
Run: 5 steps | 4,958 tokens | 4 tool calls | 0 tool errors
========================================================================
```

The error-recovery run in [`traces/unknown.txt`](traces/unknown.txt) asks about
`TXN-99999`. `get_transfer` and `get_logs` both return `TRANSFER_NOT_FOUND`; the
agent does not crash or invent a record, and instead asks the customer to verify
the reference. That run ended in 3 steps with 2 tool errors.

---

## 10. Things to try

- **See the budget stop:** `python agent.py --budget 1500`. It halts before
  executing tools once the budget is crossed.
- **See the step limit:** `python agent.py --max-steps 2`.
- **Change the scenario:** edit `CASES` to ask about `TXN-10046`. That transfer
  has `CONNECTION_REFUSED`, no gateway record, and an empty ledger — a retry is
  actually safe there, so the guard behaves differently.
- **Break a tool:** temporarily raise an exception inside `get_logs` and watch
  the model receive `TOOL_CRASH` and adapt.
- **Make the model loop:** remove the `seen_calls` check and lower `max_steps`;
  a confused model can otherwise repeat one call forever.
- **Raise reasoning effort:** change `reasoning_effort="low"` to `"medium"` or
  `"high"` and compare quality, latency, and token use.
- **Swap models:** set `GROQ_MODEL` to another Groq tool-calling model.

---

## 11. Design notes

- **State is just a list of messages.** There is no separate memory object.
- **The model is stateless.** Every request sends the full history; that is why
  token cost grows with each step.
- **Tools are plain functions.** The schemas are the contract; the registry is a
  dict.
- **Safety lives in code, not only in the prompt.** The retry guard is enforced
  in `retry_transfer()`.
- **Everything is local and fake.** No customer data, no real payments, no
  external services besides Groq.

This is intentionally a learning artifact, not production infrastructure. A real
system would add authentication, audit logging, idempotency keys, durable state,
and human approval for side effects.

---

## References

- [Groq tool use](https://console.groq.com/docs/tool-use)
- [Groq API reference](https://console.groq.com/docs/api-reference)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
