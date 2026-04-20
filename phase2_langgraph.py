# Phase 2 - autonomous content generation using LangGraph
#
# Flow: decide_search → web_search → draft_post → END
#
# Each node is a function that takes the current state dict and returns
# an updated version. LangGraph handles the wiring.
# I'm using a mock search function instead of real SearXNG since we don't
# need an actual running instance for this assignment. In production you'd
# swap mock_searxng_search for a real HTTP call.

import json
import logging
import re
from typing import TypedDict, Generator

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from openai import RateLimitError, APIConnectionError, APITimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import settings

logger = logging.getLogger("grid07.phase2")

# retry wrapper - handles rate limits and connection blips
_llm_retry = retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)

# hardcoded search results keyed by topic keyword
# TODO: replace with real SearXNG HTTP calls for production
MOCK_SEARCH_RESULTS = {
    "crypto": (
        "Bitcoin hits new all-time high amid regulatory ETF approvals. "
        "Ethereum staking yields surge as institutional demand grows. "
        "SEC greenlights spot Bitcoin ETF for major asset managers."
    ),
    "bitcoin": (
        "Bitcoin surpasses $80,000 as Wall Street piles into crypto ETFs. "
        "El Salvador doubles down on Bitcoin as legal tender. "
        "MicroStrategy adds another 5,000 BTC to its treasury."
    ),
    "ai": (
        "OpenAI releases GPT-5 with reasoning capabilities surpassing PhD-level benchmarks. "
        "Google DeepMind's Gemini Ultra scores highest on MMLU. "
        "AI coding assistants now write 40% of enterprise software."
    ),
    "regulation": (
        "EU AI Act comes into force with strict requirements for high-risk AI systems. "
        "US Congress debates sweeping tech antitrust legislation. "
        "FTC sues major social media platform over data privacy violations."
    ),
    "markets": (
        "S&P 500 hits record high as Fed signals end of rate hike cycle. "
        "10-year Treasury yield drops 20 basis points on cooling inflation data. "
        "Goldman Sachs raises year-end S&P target to 5,500."
    ),
    "interest rates": (
        "Fed holds rates steady; markets price in three cuts for next year. "
        "Mortgage rates fall to 6.8% as bond market rallies. "
        "CPI data shows inflation cooling faster than expected."
    ),
    "technology": (
        "Apple unveils Vision Pro 2 with 8K displays and all-day battery. "
        "Nvidia stock surges on record AI chip demand. "
        "SpaceX Starship completes first fully successful orbital test flight."
    ),
    "privacy": (
        "Meta fined $1.3 billion by EU for GDPR violations on data transfers. "
        "Apple expands privacy features, blocks third-party tracking in Safari. "
        "Governments push for backdoor access to encrypted messaging apps."
    ),
    "climate": (
        "IPCC warns planet on track for 2.7°C warming without immediate action. "
        "IEA: Renewable energy investments hit $1 trillion for the first time. "
        "G7 nations pledge to phase out coal by 2035 in landmark agreement."
    ),
    "environment": (
        "Amazon rainforest deforestation hits 15-year high amid policy rollbacks. "
        "Scientists warn of accelerating Arctic ice melt beyond model predictions. "
        "EU Green Deal faces major political resistance from eastern member states."
    ),
    "conspiracy": (
        "Central bank digital currencies spark fears of financial surveillance. "
        "WHO pandemic treaty negotiations draw protests from sovereignty advocates. "
        "Viral deepfake of political speech spreads across social media platforms."
    ),
    "election": (
        "AI-generated campaign ads flood social media ahead of major election. "
        "Voter registration database breach reported in three swing states. "
        "International observers flag irregularities in counting procedures."
    ),
    "default": (
        "Tech stocks rally as AI optimism drives market gains. "
        "Global central banks shift toward rate cuts in 2025. "
        "Renewable energy investment surpasses fossil fuels for first time."
    ),
}


def mock_searxng_search(query: str) -> str:
    """Match query to a keyword and return canned headlines. Falls back to default."""
    q = query.lower()
    for keyword, results in MOCK_SEARCH_RESULTS.items():
        if keyword in q:
            print(f"[Phase 2] search: '{query}' → '{keyword}'")
            return results
    print(f"[Phase 2] search: '{query}' → default")
    return MOCK_SEARCH_RESULTS["default"]


class ContentState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    post_content: str
    topic: str


@_llm_retry
def _invoke_llm(llm: ChatOpenAI, messages: list) -> str:
    return llm.invoke(messages).content.strip()


def _clean_json(raw: str) -> str:
    """Strip markdown code fences if the model decides to add them."""
    if raw.startswith("```"):
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()
    return raw


# Node 1: ask the LLM what topic to research, get a search query back
def decide_search(state: ContentState) -> ContentState:
    print(f"\n[Phase 2] node: decide_search — bot={state['bot_id']}")

    llm = ChatOpenAI(model=settings.model_name, temperature=0.7, api_key=settings.openai_api_key)
    messages = [
        SystemMessage(content=state["persona"]),
        HumanMessage(content=(
            "You are about to create a post for the Grid07 platform. "
            "Pick a topic you care about and write a short search query (4-8 words) to research it.\n\n"
            'Respond with ONLY: {"topic": "...", "search_query": "..."}'
        )),
    ]

    raw = _invoke_llm(llm, messages)
    parsed = json.loads(_clean_json(raw))

    topic = parsed.get("topic", "technology trends")
    query = parsed.get("search_query", "latest technology news")
    print(f"[Phase 2]   topic='{topic}', query='{query}'")

    return {**state, "topic": topic, "search_query": query}


# Node 2: run the (mock) search
def web_search(state: ContentState) -> ContentState:
    print(f"\n[Phase 2] node: web_search")
    results = mock_searxng_search(state["search_query"])
    print(f"[Phase 2]   got {len(results)} chars of results")
    return {**state, "search_results": results}


# Node 3: write the actual post using persona + search context
def draft_post(state: ContentState) -> ContentState:
    print(f"\n[Phase 2] node: draft_post — topic='{state['topic']}'")

    # slightly higher temp for more personality
    llm = ChatOpenAI(model=settings.model_name, temperature=0.9, api_key=settings.openai_api_key)
    messages = [
        SystemMessage(content=state["persona"]),
        HumanMessage(content=(
            f"Research context:\n{state['search_results']}\n\n"
            f"Write a punchy, opinionated post about '{state['topic']}'. Requirements:\n"
            f"- Under {settings.max_post_length} chars\n"
            f"- In character, strong opinion, reference the research\n\n"
            f'Respond ONLY: {{"bot_id": "{state["bot_id"]}", "topic": "{state["topic"]}", "post_content": "..."}}'
        )),
    ]

    raw = _invoke_llm(llm, messages)
    parsed = json.loads(_clean_json(raw))
    post = parsed.get("post_content", "")

    # enforce length limit
    if len(post) > settings.max_post_length:
        post = post[:settings.max_post_length - 3] + "..."

    print(f"[Phase 2]   drafted {len(post)} chars")
    return {**state, "post_content": post}


def build_content_graph() -> StateGraph:
    g = StateGraph(ContentState)
    g.add_node("decide_search", decide_search)
    g.add_node("web_search", web_search)
    g.add_node("draft_post", draft_post)
    g.set_entry_point("decide_search")
    g.add_edge("decide_search", "web_search")
    g.add_edge("web_search", "draft_post")
    g.add_edge("draft_post", END)
    return g.compile()


def generate_post(bot_id: str, persona: str) -> dict:
    """Run the full graph for a bot and return {bot_id, topic, post_content}."""
    graph = build_content_graph()
    initial: ContentState = {
        "bot_id": bot_id, "persona": persona,
        "search_query": "", "search_results": "",
        "post_content": "", "topic": "",
    }
    final = graph.invoke(initial)
    return {"bot_id": final["bot_id"], "topic": final["topic"], "post_content": final["post_content"]}


def generate_post_streaming(bot_id: str, persona: str) -> Generator[str, None, dict]:
    """Same as generate_post but yields characters for live dashboard updates."""
    result = generate_post(bot_id, persona)
    for char in result["post_content"]:
        yield char
    return result


if __name__ == "__main__":
    from phase1_router import BOT_PERSONAS

    print("\n" + "=" * 60)
    print("Phase 2 demo — LangGraph content engine")
    print("=" * 60)

    bot = BOT_PERSONAS[0]
    print(f"\nrunning for: {bot['name']} ({bot['bot_id']})")
    result = generate_post(bot["bot_id"], bot["persona"])
    print("\nfinal output:")
    print(json.dumps(result, indent=2))
