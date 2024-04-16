import os
import sys
import json
from typing import TypedDict, List
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END

load_dotenv()

llm = ChatOpenAI(model="gpt-4o", temperature=0)
search = TavilySearchResults(max_results=4)
MAX_LOOPS = 4


class State(TypedDict):
    question: str
    subqueries: List[str]
    findings: List[dict]
    verdict: str
    missing: str
    iter: int
    report: str


def plan_node(state):
    prompt = f"""Break this research question into 3 focused sub-queries for web search.
Return ONLY a JSON array of strings.

Question: {state['question']}
"""
    out = llm.invoke(prompt).content.strip().strip("`").lstrip("json").strip()
    queries = json.loads(out)
    print(f"[plan] {queries}")
    return {"subqueries": queries, "iter": state.get("iter", 0) + 1}


def search_node(state):
    findings = list(state.get("findings", []))
    for q in state["subqueries"]:
        print(f"[search] {q}")
        results = search.invoke(q)
        for r in results:
            findings.append({"query": q, "url": r["url"], "content": r["content"][:1500]})
    return {"findings": findings}


def judge_node(state):
    snippets = "\n\n".join(f"- {f['content'][:300]}" for f in state["findings"][-12:])
    prompt = f"""Question: {state['question']}

Findings so far:
{snippets}

Is this enough to write a solid answer? Reply JSON:
{{"verdict": "good" or "more", "missing": "what's still unclear (if more)"}}
"""
    out = llm.invoke(prompt).content.strip().strip("`").lstrip("json").strip()
    j = json.loads(out)
    print(f"[judge] {j}")
    return {"verdict": j["verdict"], "missing": j.get("missing", "")}


def followup_node(state):
    prompt = f"""Original question: {state['question']}
Still unclear: {state['missing']}

Give 2 more focused web search queries as a JSON array of strings."""
    out = llm.invoke(prompt).content.strip().strip("`").lstrip("json").strip()
    queries = json.loads(out)
    print(f"[followup] {queries}")
    return {"subqueries": queries, "iter": state["iter"] + 1}


def write_node(state):
    sources = "\n\n".join(f"[{f['url']}]\n{f['content']}" for f in state["findings"])
    prompt = f"""Write a clean markdown report answering: {state['question']}

Use these sources (cite as [n] referencing the order):
{sources}

Sections: TL;DR, Background, Key Points, References."""
    report = llm.invoke(prompt).content
    return {"report": report}


def route_after_judge(state):
    if state["verdict"] == "good" or state["iter"] >= MAX_LOOPS:
        return "write"
    return "followup"


def build_graph():
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("search", search_node)
    g.add_node("judge", judge_node)
    g.add_node("followup", followup_node)
    g.add_node("write", write_node)

    g.set_entry_point("plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "judge")
    g.add_conditional_edges("judge", route_after_judge, {"followup": "followup", "write": "write"})
    g.add_edge("followup", "search")
    g.add_edge("write", END)
    return g.compile()


def main(question):
    app = build_graph()
    final = app.invoke({"question": question, "findings": [], "iter": 0})
    out = Path("report.md")
    out.write_text(f"# Research: {question}\n\n{final['report']}\n")
    print(f"\nreport saved to {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('usage: python run.py "your question"')
        sys.exit(1)
    main(" ".join(sys.argv[1:]))
