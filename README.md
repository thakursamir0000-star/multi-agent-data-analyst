# 🤖 Multi-Agent Data Analyst

**🔗 Live App:** [multi-agent-data-analyst.streamlit.app](https://multi-agent-data-analyst-qyzldehynt3vfjoyjumvev.streamlit.app/) · [![CI](https://github.com/thakursamir0000-star/multi-agent-data-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/thakursamir0000-star/multi-agent-data-analyst/actions/workflows/ci.yml)

An autonomous, multi-agent data analysis system powered by **LangGraph**, **Groq**, and **Streamlit**. Upload any CSV/Excel dataset, ask questions in plain English, and watch specialized AI agents plan, compute, analyze, and verify insights — all with full observability.

**Result:** studying the wrong answers and fixing what each agent sees raised accuracy from **78.3% to 96.1%** on a 43-question benchmark (3 runs per question), with 29% fewer tokens. On questions never used for tuning, it rose from 68% to 92%.

**Try it in one click:** open the [live app](https://multi-agent-data-analyst-qyzldehynt3vfjoyjumvev.streamlit.app/), press **Try it with sample sales data**, and pick one of the example questions.

The same tools are also available to any AI assistant through an **[MCP server](#mcp-server)** (Claude Desktop, IDEs, other agents): exact deterministic analysis, read-only SQL, charts, sandboxed pandas, and the whole multi-agent pipeline as one tool.

![The app answering "Show total revenue by category as a bar chart" with a summary and a chart; the sidebar lists the Planner, Coder, Analyst and Critic steps](docs/images/answer-with-chart.png)

**Every agent step is shown, with its time and tokens:**

![The Agent Trace sidebar with the Planner and Coder steps open, showing input, output, time and tokens](docs/images/agent-trace.png)

*Screenshots from the live app with the sample sales data.*

---

## Architecture

```mermaid
graph TD
    U["👤 User"] -->|upload + query| APP["Streamlit UI"]
    APP -->|invoke| GRAPH["LangGraph StateGraph"]
    
    GRAPH --> PLANNER["🧠 Planner<br/>Breaks query into sub-tasks"]
    PLANNER --> CODER["💻 Coder<br/>Calls a core tool or writes pandas code"]
    CODER --> CORE["📐 Core tools<br/>describe · group_aggregate · SQL · charts"]
    CORE --> CODER
    CODER --> SANDBOX["🔒 Sandbox<br/>Separate, killable process"]
    SANDBOX --> CODER
    MCPC["🔌 MCP client"] -->|tools| MCP["MCP server"]
    MCP --> CORE
    MCP -->|analyze_question| GRAPH
    CODER --> ANALYST["📊 Analyst<br/>Synthesizes insights"]
    ANALYST --> CRITIC["🔍 Critic<br/>Fact-checks against data"]
    
    CRITIC -->|✅ PASS| APP
    CRITIC -->|↩️ retry ≤2| CODER
    CRITIC -->|⚠️ escalate| HUMAN["🤚 HumanInput<br/>Asks for clarification"]
    HUMAN --> PLANNER

    style SANDBOX fill:#1a1a2e,stroke:#e94560,color:#fff
    style GRAPH fill:#0f3460,stroke:#16213e,color:#fff
    style APP fill:#533483,stroke:#2b1055,color:#fff
```

### Agent Roles

| Agent | Role | Temperature |
|-------|------|-------------|
| **Planner** | Breaks queries into concrete, self-contained sub-tasks, each stating the question's filters | 0.2 |
| **Coder** | Generates Python code (or a core tool call) for each sub-task, with the user's question in view | 0.1 |
| **Analyst** | Turns code outputs into plain-English, data-backed insights | 0.3 |
| **Critic** | Checks the answer against the question, the code and its outputs, including that every filter was applied | 0.1 |
| **HumanInput** | Pauses graph for human clarification when needed | N/A |

### State Flow

```
user_query → Planner → sub_tasks → Coder (loop) → code_outputs 
→ Analyst → draft_insight → Critic → verified_insight → User
```

---

## Setup

### Prerequisites
- Python 3.11+
- A [Groq API key](https://console.groq.com/)

### Installation

```bash
# Clone the repository
git clone https://github.com/thakursamir0000-star/multi-agent-data-analyst.git
cd multi-agent-data-analyst

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Generate Sample Data

```bash
python sample_data/generate.py
```

### Run the App

```bash
streamlit run app/main.py
```

Open your browser to `http://localhost:8501`.

---

## Usage

1. **Upload** a CSV or Excel file, or click **Try it with sample sales data** to start without one.
2. **Ask** a question in the chat input (e.g., "What are the top 5 products by revenue?").
3. **Watch** the agents work in the sidebar trace panel.
4. **Respond** if the system asks for clarification (human-in-the-loop).
5. **Review** the verified insight and any generated plots.

---

## Example Queries

Try these with the bundled `sample_data/sales_sample.csv`:

### 1. Basic Aggregation
> **"What are the top 5 products by revenue?"**

The Planner creates sub-tasks to group by product, sum revenue, sort, and display top 5. The Coder generates pandas code, and the Analyst writes a narrative citing actual revenue figures.

### 2. Correlation + Visualization
> **"Is there a correlation between discount and profit margin? Show a scatter plot."**

The system calculates a correlation coefficient and generates a scatter plot with trend line. The Critic verifies the correlation value matches the code output.

### 3. Multi-Step Analysis
> **"Summarize monthly trends and flag any anomalies."**

The Planner breaks this into: parse dates → group by month → calculate metrics → detect anomalies (z-score) → generate trend chart. The Analyst writes a narrative covering seasonal patterns and outliers.

---

## Project Structure

```
multi-agent-data-analyst/
├── agents/                    # LangGraph nodes
│   ├── state.py               # Shared TypedDict state schema
│   ├── planner.py             # Query → sub-tasks
│   ├── coder.py               # Sub-task → pandas code → execution
│   ├── analyst.py             # Code outputs → narrative insight
│   ├── critic.py              # Fact-checking & routing
│   ├── human_input.py         # Human-in-the-loop pause
│   └── graph.py               # StateGraph wiring & routing
├── core/                      # Deterministic analysis layer (see above)
│   ├── datasets.py            # Dataset registry (controlled entry point)
│   ├── analysis.py            # describe, group_aggregate, correlate, anomalies
│   ├── charts.py              # make_chart
│   ├── sql.py                 # Read-only DuckDB queries
│   ├── tools.py               # run_tool: operations by name on a dataset ID
│   ├── schemas.py             # Pydantic argument/result models
│   └── errors.py              # CoreError hierarchy
├── mcp_server/                # MCP server (python -m mcp_server)
│   ├── server.py              # create_server + CLI (stdio / Streamable HTTP)
│   ├── smoke.py               # Real-client smoke test for a running HTTP server
│   ├── tools.py               # Tool adapters over core/, sandbox and graph
│   ├── resources.py           # dataset://…/schema, trace://… resources
│   ├── prompts.py             # Reusable analysis prompts
│   └── context.py             # Config, per-client scopes, sessions
├── tools/                     # Utilities
│   ├── data_tool.py           # CSV/Excel loader + profiler
│   ├── sandbox.py             # Restricted code executor (AST scan + process isolation)
│   ├── sandbox_worker.py      # Child process that runs one snippet
│   ├── sandbox_guard.py       # Run-time audit hook: no outside files, network or programs
│   └── observability.py       # Trace logger decorator
├── app/
│   └── main.py                # Streamlit frontend
├── evaluation/
│   ├── benchmark.py           # End-to-end benchmark: ground truth, step checks, gate
│   ├── history.jsonl          # Every recorded benchmark run (trend table)
│   ├── baseline.json          # Accuracy the regression gate compares against
│   └── pricing.json           # $/1M tokens per model, for cost per question
├── Dockerfile                 # MCP server over HTTP (non-root, remote-safe defaults)
├── .github/workflows/ci.yml   # Lint, tests, benchmark
├── tests/                     # Unit & integration tests
├── sample_data/               # Sales demo data + held-out support tickets, with generators
├── logs/                      # JSONL trace logs (auto-generated)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Security

Generated code passes through layered defenses:

1. **AST pre-scan** (before anything runs): blocks dangerous calls (`open`, `exec`, `eval`, `compile`, `__import__`), dunder and frame introspection, and file/network access through allowed libraries (`pd.read_*`, `df.to_csv("path")`, `np.load`, `plt.savefig`, `pandas.io`, …), including aliased references and method names glued together from string pieces (`"to_" + "csv"`).
2. **Import whitelist**: only `pandas`, `numpy`, `matplotlib`, `math`, `statistics`, `datetime`, `json`, `re`, `io`, `base64`, `collections`, `itertools`, `functools`.
3. **Restricted builtins**: a curated safe set only.
4. **Process isolation**: each snippet runs in a fresh child Python process (`tools/sandbox_worker.py`):
   - killed on timeout (`SANDBOX_TIMEOUT_SECONDS`, measured after start-up), so a runaway loop can't keep running inside the app;
   - memory and CPU limits on Linux/macOS (`SANDBOX_MAX_MEMORY_MB`, default 2048);
   - an empty temp working directory and **no secrets in its environment** (API keys aren't passed on);
   - its own copy of the data, so a snippet that edits `df` (adds, drops or overwrites columns) can't change the session's dataset for later questions;
   - results come back as JSON only, never pickle, so a compromised child can't run code in the app.
5. **Run-time guard** (`tools/sandbox_guard.py`): just before the snippet runs, the child installs a Python audit hook, which can't be removed afterwards. It blocks writing, deleting or renaming files outside the snippet's temp folder, reading files outside that folder and the Python installation (so not the project's `.env`), network connections and starting other programs. This catches what a static scan can't: a review showed that `df.agg(name, 0, path)` with `name` built at run time reached `DataFrame.to_csv` and wrote a file outside the sandbox. Tests reproduce that and similar attempts.
6. **Deterministic core tools first**: common questions are answered by tested functions, not generated code (see below).

`SANDBOX_ISOLATION=thread` runs snippets in-process instead, without the process boundary or the run-time guard (faster for local development only). The guard is strong protection for a single-user data app, but an audit hook is not an operating-system boundary: for hostile multi-tenant use, also run the sandbox worker in a container with a read-only file system, no network and resource limits.

---

## Deterministic Core Layer

`core/` holds deterministic data-analysis operations that the agents call instead of generating code for common questions. The LLM chooses an operation; tested code computes the exact result:

```
Common question   → Coder picks a core tool → core function → exact, structured result
Unusual question  → Coder writes pandas code → sandbox (run_pandas fallback)
```

This cuts down how much of the numerical work depends on generated Python. The layer has no LLM or MCP code, so the LangGraph app now and an MCP server later can both use it.

**Dataset registry** (`core/datasets.py`). The only way data enters the core layer. `DatasetRegistry` accepts uploads (the Streamlit app registers every upload), in-memory DataFrames, and bare file names from one approved directory. Every dataset gets a stable ID (`ds_` + 16 hex characters, derived from its name and content), and every other call refers to it by that ID. An ID is never treated as a path, and file names are only opened after the registry checks that they resolve to a regular file directly inside the approved directory. Inputs such as `../../secret.txt` or `C:\Users\...` are rejected. The registry exposes metadata, the column schema, the profile and a *copy* of the DataFrame.

**Deterministic tools** (`core/analysis.py`, `core/charts.py`, `core/sql.py`), all reachable by name through `core.tools.run_tool(registry, dataset_id, tool, arguments)`:

| Tool | What it does |
|------|--------------|
| `describe` | count, nulls, mean, std, min, quartiles, max for numeric columns |
| `group_aggregate` | `count` / `sum` / `mean` / `median` / `min` / `max` of a column per group |
| `correlate` | pairwise Pearson or Spearman correlations |
| `detect_anomalies` | IQR outliers (default, k = 1.5) or z-score outliers |
| `make_chart` | bar / line / scatter / histogram as a base64 PNG plus the plotted values |
| `query_sql` | one read-only DuckDB `SELECT` over the registered datasets |

Arguments are validated by strict Pydantic models, where unknown keys and wrong types are rejected. Results are Pydantic models that serialize to JSON. Tools always work on the dataset exactly as uploaded, never on changes that sandbox code made to `df`.

**DuckDB SQL** (`core/sql.py`). A query must be exactly one statement (counted by DuckDB's own parser, so comments, strings and whitespace cannot hide a second one). Its statement type must be `SELECT`, and it must start with `SELECT`, `WITH`, `FROM`, `VALUES` or `(`. This rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`, `COPY`, `PRAGMA`, `SET` and similar statements. File, network and nested-query functions (`read_csv`, `glob`, `query`, …) are refused before execution. Each query then runs in a fresh in-memory database with:
- external access disabled and no temp directory;
- Python variable lookup off and the configuration locked;
- only the registered datasets visible as tables;
- a row cap and a timeout.

**`run_pandas` fallback.** When no tool fits (derived columns, date parsing, reshaping, custom plots), the Coder writes pandas code that runs in the existing sandbox, unchanged. Tool errors go through the Coder's normal self-correction, so the LLM can retry with a fixed tool call or switch to code. Set `ENABLE_CORE_TOOLS=false` to go back to the code-only Coder.

**Security boundaries.** The registry decides which data exists, and nothing in `core/` opens a path supplied by a caller. SQL can only read registered tables. The sandbox keeps its own AST scan, import whitelist and timeout for generated code.

**Registry scope.** A registry is the unit of data visibility: every tool on it, including `query_sql` joins, can read everything registered in it. The Streamlit app keeps one registry per browser session, and the MCP server keeps one per client session (below).

---

## MCP Server

`mcp_server/` exposes the analyst to any [Model Context Protocol](https://modelcontextprotocol.io) client.

```bash
python -m mcp_server                             # stdio: the client starts one process per user
python -m mcp_server --http --port 8000          # Streamable HTTP at http://127.0.0.1:8000/mcp
```

**Docker** (HTTP, non-root, remote-safe defaults: code execution off, no server files exposed):

```bash
docker build -t agentai-mcp .
docker run -p 8000:8000 agentai-mcp                                       # http://localhost:8000/mcp
docker run -p 8000:8000 -e AGENTAI_MCP_ALLOW_RUN_PANDAS=true agentai-mcp  # trusted clients only
python -m mcp_server.smoke http://localhost:8000/mcp                      # check a running server
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "data-analyst": {
      "command": "/path/to/multi-agent-data-analyst/venv/bin/python",
      "args": ["-m", "mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/multi-agent-data-analyst",
        "GROQ_API_KEY": "gsk_..."
      }
    }
  }
}
```

| Kind | Name | What it does |
|---|---|---|
| Tools | `open_session`, `register_dataset`, `list_datasets`, `get_dataset_schema`, `get_dataset_profile` | Sessions and data (upload CSV/Excel, or a file from the approved data folder) |
| Tools | `describe`, `group_aggregate`, `correlate`, `detect_anomalies`, `query_sql`, `make_chart` | Exact, deterministic analysis; charts return a PNG plus the plotted values |
| Tools | `run_pandas` | Sandboxed pandas when no tool fits (permission-gated) |
| Tools | `analyze_question` | The whole multi-agent pipeline on one question (permission-gated; uses the server's Groq key) |
| Resources | `dataset://{id}/schema`, `trace://{run_id}` | Column schema; the step-by-step trace of an `analyze_question` run |
| Prompts | `analyze_dataset`, `data_quality_report` | Ready-made instructions for the client's model |

**Isolation and permissions.**
- **stdio:** one process serves exactly one client, so the process owns one local scope; `run_pandas` and `analyze_question` are on by default.
- **Streamable HTTP:** MCP requests carry no client identity, so a client calls `open_session` and passes the returned unguessable token on every call; each token has its own datasets and traces, and unknown or idle sessions are refused. Code execution is **off** by default (`AGENTAI_MCP_ALLOW_RUN_PANDAS=true` / `AGENTAI_MCP_ALLOW_ANALYZE_QUESTION=true` to enable), server files aren't exposed unless `AGENTAI_DATA_DIR` is set, and uploads are capped.
- **Remote SQL policy:** over HTTP, `query_sql` also refuses functions that describe the server instead of the data — `current_setting()`, `duckdb_settings()`, `version()`, every `duckdb_*()` / `pragma_*()` function, the session user and the clock (its offset reveals the server's time zone). Local use keeps the standard policy.

**Tested with a real client at three levels:**
- `tests/test_mcp_server.py` drives every tool through the server in-process, including session isolation between two HTTP clients;
- `tests/test_mcp_stdio.py` starts `python -m mcp_server` as its own process and talks to it with the official MCP client over stdio — the path Claude Desktop uses;
- `tests/test_mcp_http.py` does the same over Streamable HTTP, and CI's **docker** job builds the image, starts the container and runs the same checks (`mcp_server/smoke.py`) against it.

---

## Observability

Every node transition is logged to:
- **In-state `trace_log`**: Consumed by the Streamlit trace panel for real-time display.
- **Disk JSONL files**: `logs/trace_{thread_id}.jsonl` for post-hoc analysis.

Each log entry contains:
```json
{
  "timestamp": "2024-01-15T10:30:45.123Z",
  "node_name": "Coder",
  "input_summary": "query=top 5 products, task_idx=0",
  "output_summary": "updated_keys=[code_outputs, current_task_index]",
  "tokens_used": 1834,
  "input_tokens": 1512,
  "output_tokens": 322,
  "latency_ms": 1234.56,
  "error": null
}
```

---

## Evaluation

`evaluation/benchmark.py` runs the full graph on questions whose answers are computed directly in pandas. There are two suites:

- **`sales`, the development set** — 22 questions about `sample_data/sales_sample.csv`. Agent changes are made by studying its failures.
  - **15 basic:** totals, rankings, a correlation, a month-level trend, a profit margin, missing values, a top-3.
  - **7 multi-step:** filter + group + compare. Examples: the top region *in 2025*, the average discount on large orders, the category with the highest margin (two categories are 0.2 points apart), the half-year revenue change.
- **`support`, the held-out set** — 21 questions (8 basic, 13 multi-step) about `sample_data/support_tickets.csv`, a different table of customer-support tickets. It was written before the agent changes and is never used to tune them, so it shows whether an improvement generalizes.
  - Each filtered question has a different answer from the same question asked of the whole table, so a skipped filter shows up as a miss.

An answer counts as correct when the final insight states the expected number (normal rounding, `%`, `K`/`M` allowed) or every expected name.

**Step checks.** Accuracy alone doesn't say *which agent* went wrong, so for every question that filters rows (a year, a region, a threshold) the benchmark also checks:
- whether the Planner's sub-tasks mention every condition;
- whether one code step applies all of them. Each step runs as a separate snippet on the full table, so a filter in one step doesn't carry over to the next.

These checks read the text of the plan and the code, so they are a proxy: a step that mentions a value without filtering on it still passes.

**Failure types.** Every miss gets a type:

| Type | Meaning |
|---|---|
| asked for clarification | The question ended in a clarification request instead of an answer |
| ignored a filter | No step applied the question's filter |
| wrong time period | The same, when the missing filter is a year |
| wrong result | Wrong answer, with the filters present |
| no answer | The pipeline returned an empty answer |

API errors such as rate limits are counted separately and never as misses.

| Metric | Meaning |
|---|---|
| Accuracy (± spread) | Final insight contains the right answer; with `--repeats`, the spread across runs |
| Basic / multi-step | Accuracy per question level |
| Same outcome every run | Share of questions that are always right or always wrong across repeats |
| Verified by critic / verified but wrong | How often the Critic passed the answer, and how often it passed a wrong one |
| Clarification requests | Questions that ended in human-in-the-loop instead of an answer |
| Mean retries | Critic → Coder retries per question |
| Core-tool share | Steps answered by deterministic tools instead of generated pandas |
| Latency p50 / p95, tokens and cost per question, cost per correct answer | What an answer costs, from `evaluation/pricing.json` |
| Filters in the plan / applied in one code step | Step checks over the questions that filter rows |
| Failure types | Why each miss happened (table above) |

```bash
python evaluation/benchmark.py --dry-run --suite all                      # questions + ground truth, no LLM
python evaluation/benchmark.py                                            # sales suite, needs GROQ_API_KEY
python evaluation/benchmark.py --suite support                            # the held-out suite
python evaluation/benchmark.py --suite support --label after --resume     # finish an interrupted run
LLM_PROVIDER=gemini LLM_REQUESTS_PER_MINUTE=10 python evaluation/benchmark.py   # on Gemini's free tier
LLM_PROVIDER=openrouter python evaluation/benchmark.py --results-dir evaluation/results/openrouter  # paid, one pinned provider
python evaluation/benchmark.py --level multi_step --repeats 3             # harder questions, 3 runs each
python evaluation/benchmark.py --models openai/gpt-oss-120b,openai/gpt-oss-20b   # side-by-side comparison
python evaluation/benchmark.py --label after --gate                       # label the run; fail on a regression
python evaluation/benchmark.py --history                                  # trend table of recorded runs
```

A full run of one suite uses most of Groq's free daily token allowance for one model, so CI doesn't spend it on every push. Start it from **Actions → CI → Run workflow**: pick a model or **compare-all**, a suite, 1–3 runs per question and an optional label. The weekly scheduled run uses the sales suite. The tables appear in the run summary.

**Interrupted runs and request budgets.**
- Each finished question is saved to `evaluation/results/progress/` as soon as it completes.
- `--resume` reuses those answers and runs only the rest. Questions that ended in an API error are run again; finished ones never are.
- Free tiers count requests as well as tokens, so the report also shows the LLM requests per question and the time spent waiting on rate limits.
- On OpenRouter it also shows which upstream provider answered each call, as OpenRouter reports it, and the cost OpenRouter billed (reasoning tokens included). `--results-dir` keeps each experiment's files apart.
- Only finished runs go into the history. A run stopped by a daily limit says so and is finished later with `--resume`.

**Tracking and the regression gate.**
- Every run appends one line per suite and model to `evaluation/history.jsonl`: date, commit, label, the counts above and the failure types. `--history` prints them as a trend table.
- In CI, the updated file is part of the run's artifact, and the summary shows the new lines, so they can be added to the repo.
- `--gate`, which CI always uses, fails the run when accuracy falls more than 0.10 below `evaluation/baseline.json` for that suite and model.
- The gate also fails when fewer than 90% of the questions could be scored (for example after rate limits), because an incomplete run can't be compared. Per-minute rate limits are retried: each Groq call retries up to `GROQ_API_RETRIES` times (default 6) after Groq's suggested wait, and a question that still fails is retried up to three more times, the later ones after a full minute, because one question can use more tokens than the free tier's 8,000 per minute. Run one evaluation at a time on a shared key. A daily limit stops a model's run early with a note (the next model has its own quota), and errors are reported separately from accuracy — a run in which nothing could be scored fails instead of reporting 0%. Costs use the list prices in `evaluation/pricing.json`; check them against [groq.com/pricing](https://groq.com/pricing) before quoting. `compare-all` runs `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` (Groq retired the Llama 3 models this list used to include); qwen has no price in the file, so its cost shows as –.

### Results

#### Starting point

Two CI runs with `openai/gpt-oss-120b` on Groq, one pass over the 22 sales questions each:

| Run | Accuracy | Basic | Multi-step | Verified but wrong | Clarification requests | Latency p50 / p95 | Tokens / question | Cost / question |
|---|---|---|---|---|---|---|---|---|
| 2026-11-01 | **17 / 22** (0.77) | 14 / 15 | 3 / 7 | 4 | 1 | 29.5 s / 65.0 s | 7,404 | $0.0019 |
| 2026-11-04 | **18 / 22** (0.82) | 14 / 15 | 4 / 7 | 3 | 1 | 29.6 s / 54.1 s | 8,293 | $0.0021 |

The grader at the time scored these runs 14 / 22 and 16 / 22. It marked five answers wrong (#8, #12 and #15 in the first run, #8 and #12 in the second) although each one named the expected product or month: names were compared character by character, and gpt-oss writes typography such as no-break spaces. The matcher now ignores spacing, invisible characters and special hyphens (with tests), and the table counts those answers as correct.

What the misses show:
- **Basic questions are nearly solved.** The one miss in both runs, #11 *"What was the total revenue in 2024?"*, ended in a clarification request instead of an answer.
- **Multi-step questions are the weak spot** (3 / 7 and 4 / 7). In #17, #21 and #22, in both runs, the answer was computed over the whole table instead of the filtered rows. #21 is the clearest case: the answer says the data was filtered to the West region, but its 1,461 units for Accessory S is that product's total across *all* regions; in the West, Gadget Z leads with 440. #19, the first half of 2024 versus the first half of 2025, was wrong in one run (the full year 2024 was used) and right in the other.
- **The Critic approved those wrong answers** (3–4 per run). It checks that the code ran and the answer is clear, but not that the question's filter was applied.
- Answers cost about $0.002 each at Groq list prices and take about 30 s (p50), mostly several LLM calls between Planner, Coder and Critic.

**Why the filters were lost, and what changed.** Reading the code behind those misses showed four causes, one per agent:

| Cause | Change |
|---|---|
| Each sub-task runs as a separate snippet on the full table, but the Planner often made "filter to the West" a sub-task of its own, so the next sub-task summed every region. | The Planner is told that nothing carries over between sub-tasks: every sub-task states all of the question's conditions, and one sub-task is preferred when it can answer the question. |
| The Coder saw only its sub-task, never the question. Its tool menu also pushed `group_aggregate`, which always uses every row. | The Coder gets the question (and any clarification from the user). The menu says which tools use every row, and that a subset needs `query_sql` with `WHERE` or code. |
| The Critic saw the answer and the printed outputs, but not the question or the code, so it couldn't notice a missing filter. | The Critic gets the question, the plan and each step's code or tool call. It must fail an answer whose numbers come from a step that skips one of the question's conditions. It asks for clarification only when the question itself is ambiguous. |
| When the Critic asked for a retry, its feedback reached only the retry's first sub-task: the Coder cleared it after one step. | The feedback stays for every sub-task of the retry; a new plan clears it. |

#### Before → after, measured

**How it was measured:**
- **Same model on both sides:** `openai/gpt-oss-120b` through OpenRouter. Every call was pinned to one upstream provider (Prime Intellect) with fallbacks off. All 1,268 answered calls were served by it.
- **"Before"** ran a copy of this code with the Planner, Coder, Critic and state from before the fixes. Everything else (benchmark, tools, data, provider settings) was identical, checked file by file.
- **Size:** both suites, 3 runs per question per side, 129 answers per side. There were 0 API errors.
- **Held-out set:** the `support` suite was written before the fixes and wasn't used to tune them.
- **Not mixed with the CI runs above:** those used another provider, so their numbers are kept separate.
- **Strict grading for every number below:** for a "which …" question, the first option the answer names must be the expected one. The earlier grader accepted the expected name anywhere in the answer.
  - The saved answers were graded again offline with `rescore()`, with no new LLM calls.
  - This changed 9 grades, all "before" answers going from pass to fail: #111, #113 and #121, each of which named the wrong team or channel first.
- **Three sets of runs:**
  - **"Before":** the old agents.
  - **"After":** the agent fixes.
  - **"After v2":** the agent fixes, plus the Coder repairing code that comes back with literal `\n` instead of line breaks. It was measured in three fresh runs.

| | Before | After | **After v2** |
|---|---|---|---|
| Correct, both suites | 101 / 129 (78.3%) | 121 / 129 (93.8%) | **124 / 129 (96.1%)** |
| Correct in each run (of 43) | 32, 35, 34 | 40, 40, 41 | **42, 42, 40** |
| Support (held out) | 43 / 63 | 58 / 63 | **58 / 63** |
| Sales (development) | 58 / 66 | 63 / 66 | **66 / 66** |
| Multi-step questions | 33 / 60 (55%) | 53 / 60 (88%) | **55 / 60 (92%)** |
| Critic approved a wrong answer | 27 | 8 | **5** |
| LLM calls per question | 5.6 | 4.3 | **4.2** |
| Tokens per question (input / output) | 5,556 / 631 | 4,034 / 394 | **4,002 / 386** |
| Latency p50 / p95, support | 11.8 / 30.9 s | 8.6 / 14.7 s | **6.5 / 9.1 s** |
| Latency p50 / p95, sales | 9.2 / 26.2 s | 6.8 / 10.8 s | **6.2 / 9.1 s** |
| Billed by OpenRouter | $0.0304 | $0.0217 | **$0.0202** |

**What changed:**
- **The fixed questions are the split-filter pattern.** Before, the plan filtered in one step (for example, keep Billing tickets from 2024), then ran `describe` or `group_aggregate` over the whole table in the next. After, a single step applies the filter itself: `query_sql` with `WHERE`, or a filtered DataFrame.
  - #112 and #115 went from 0 / 3 to 3 / 3.
  - #110 and #119 went from 1 / 3 to 3 / 3.
- **The Coder repair fixed the remaining sales misses.** The two "after" misses on sales #6 and #21 came from code with literal `\n` that couldn't run. With the repair, sales is 66 / 66.
- **Cheaper and faster:** compared with "before", "after v2" uses about 25% fewer calls and 29% fewer tokens per question, and its slowest answers (p95) are about three times as fast.

**Statistical tests, "before" → "after v2":**
- **The percentage gain:** accuracy rose by 17.8 points, from 78.3% to 96.1%.
- **By question (the conservative test):** 11 questions were right in more of their three runs and 2 in fewer. A two-sided sign test gives **p = 0.022**, so the improvement is significant at the 5% level.
- **By run:** 25 answers went from wrong to right and 2 from right to wrong, an exact McNemar **p < 0.0001**. This overstates the certainty, because the three runs repeat the same questions.
- **The Coder repair on its own** (121 → 124) is too small a difference to test.

**Still wrong:**
- **#121, "Which team resolves Urgent tickets fastest?":** wrong in all three runs. The Planner filters `priority == 'High'` instead of `'Urgent'`. It's a held-out question, so it isn't tuned for.
- **#109 and #117:** each failed once, in run 3, when their SQL query didn't run.

All OpenRouter runs together (387 answers) cost **US$0.072**.

The regression gate's baseline is unchanged: CI benchmarks `gpt-oss-120b` on Groq, and these runs used another provider. A Gemma 4 31B run on the free Gemini tier was stopped partway through and isn't reported here.

Pick **compare-all** in the workflow to add other models side by side.

---

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest tests/
```

The suite needs no API key (LLM calls are mocked). It covers the agents and graph routing, the core tools and SQL policies, the sandbox's static checks and its process isolation (timeouts, data copies, no secrets in the child, results that can't be spoofed), the MCP server end to end (in-process, and as a real process over stdio and HTTP), and the benchmark's scoring. CI runs lint and tests on two dependency generations (pandas 2 / DuckDB 1 and the latest), builds and smoke-tests the Docker image, and runs the LLM benchmark on demand.

---

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `LLM_PROVIDER` | `groq` | `groq`, `gemini` or `openrouter` |
| `GROQ_API_KEY` | (required for Groq) | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model to use |
| `GEMINI_API_KEY` | (required for Gemini) | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Gemini model to use |
| `OPENROUTER_API_KEY` | (required for OpenRouter) | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `openai/gpt-oss-120b` | OpenRouter model to use |
| `OPENROUTER_PROVIDER` | `primeintellect` | Upstream provider(s) OpenRouter may use, in order |
| `OPENROUTER_ALLOW_FALLBACKS` | `false` | Let OpenRouter switch to another provider (off for benchmarks: providers serve the model at different precisions) |
| `MAX_RETRIES` | `2` | Max Critic → Coder retries |
| `LLM_API_RETRIES` | `6` | Attempts for one LLM call after a rate limit (`GROQ_API_RETRIES` still works) |
| `LLM_REQUESTS_PER_MINUTE` | `0` (off) | Pace LLM requests below a free tier's per-minute limit |
| `SANDBOX_TIMEOUT_SECONDS` | `30` | Code execution timeout |
| `SANDBOX_ISOLATION` | `process` | `process` (separate, killable child) or `thread` (in-process, for development) |
| `SANDBOX_MAX_MEMORY_MB` | `2048` | Memory limit for sandboxed code (Linux/macOS) |
| `MAX_UPLOAD_MB` | `50` | Maximum file upload size |
| `ENABLE_CORE_TOOLS` | `true` | Let the Coder use deterministic core tools (`false` = code only) |
| `AGENTAI_DATA_DIR` | `sample_data/` on stdio, none on HTTP | Folder the MCP server may register files from |
| `AGENTAI_MCP_ALLOW_RUN_PANDAS` | on (stdio) / off (HTTP) | Expose `run_pandas` over MCP |
| `AGENTAI_MCP_ALLOW_ANALYZE_QUESTION` | on (stdio) / off (HTTP) | Expose `analyze_question` over MCP |
| `AGENTAI_MCP_MAX_UPLOAD_MB` | `20` (stdio) / `5` (HTTP) | MCP upload limit |

---

## License

MIT
