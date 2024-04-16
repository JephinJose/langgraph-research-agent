# LangGraph Research Agent

A research agent built with LangGraph. It runs a plan, search, judge, write loop and stops once the judge decides the answer is good enough, or after 4 iterations.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
export TAVILY_API_KEY=tvly-...
python run.py "what's the deal with Mamba state space models?"
```

Outputs a markdown report.

## Why LangGraph

LangChain's built-in agents can be hard to debug since a lot happens implicitly. LangGraph makes the flow an explicit state machine, so you can see exactly which node ran and why.

## Nodes

- `plan`: breaks the question into 3 sub-queries
- `search`: runs a Tavily web search for each sub-query
- `judge`: decides if the findings are enough to answer, or what's still missing
- `followup`: generates more targeted search queries if the judge isn't satisfied
- `write`: produces the final markdown report

## Notes

- Tavily is built for LLM consumption, which makes it a better fit here than a raw search API
- Capped at 4 loops so it can't spiral indefinitely
- State is a simple TypedDict, nothing fancy

## Not run

This needs both an `OPENAI_API_KEY` and a `TAVILY_API_KEY`, neither of which are available in this environment, so it hasn't been executed end to end here. The code has been reviewed and cleaned up but not verified against live API calls.
