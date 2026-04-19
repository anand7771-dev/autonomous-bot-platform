"""
=============================================================================
Phase 2: The Autonomous Content Engine (LangGraph)
=============================================================================
This module implements the autonomous content generation engine for Grid07
bots using a LangGraph state machine.

LangGraph Node Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │                   START                                 │
    │                     │                                   │
    │            ╔═════════════════╗                          │
    │            ║  decide_search  ║  Node 1                 │
    │            ║  (LLM decides   ║                          │
    │            ║   what topic to ║                          │
    │            ║   research and  ║                          │
    │            ║   formats query)║                          │
    │            ╚═════════════════╝                          │
    │                     │                                   │
    │            ╔═════════════════╗                          │
    │            ║   web_search    ║  Node 2                 │
    │            ║  (executes mock ║                          │
    │            ║   searxng tool, ║                          │
    │            ║   gets context) ║                          │
    │            ╚═════════════════╝                          │
    │                     │                                   │
    │            ╔═════════════════╗                          │
    │            ║   draft_post    ║  Node 3                 │
    │            ║  (LLM generates ║                          │
    │            ║   280-char post ║                          │
    │            ║  as strict JSON)║                          │
    │            ╚═════════════════╝                          │
    │                     │                                   │
    │                    END                                  │
    └─────────────────────────────────────────────────────────┘

Output Contract:
    The final state must be a strict JSON object:
    {
        "bot_id": "...",
        "topic": "...",
        "post_content": "..."
    }
=============================================================================
"""

import json
import logging
import re
from typing import TypedDict, Generator

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from openai import RateLimitError, APIConnectionError, APITimeoutError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from config import settings

logger = logging.getLogger("grid07.phase2")

# ---------------------------------------------------------------------------
# Retry Decorator for LLM Calls
# ---------------------------------------------------------------------------

_llm_retry = retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)

# ---------------------------------------------------------------------------
# Mock Search Tool
# ---------------------------------------------------------------------------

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
    """
    Simulates a SearXNG web search by returning hardcoded news headlines
    based on keywords found in the query string.

    Args:
        query (str): The search query string generated by the LLM.

    Returns:
        str: A string of simulated news headlines relevant to the query.
    """
    query_lower = query.lower()

    for keyword, results in MOCK_SEARCH_RESULTS.items():
        if keyword in query_lower:
            logger.debug("Mock search '%s' → matched keyword '%s'", query, keyword)
            print(f"[Phase 2] 🔍 Mock search for '{query}' → matched keyword '{keyword}'")
            return results

    print(f"[Phase 2] 🔍 Mock search for '{query}' → using default results")
    return MOCK_SEARCH_RESULTS["default"]


# ---------------------------------------------------------------------------
# LangGraph State Definition
# ---------------------------------------------------------------------------

class ContentState(TypedDict):
    """Shared state that flows between LangGraph nodes."""
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    post_content: str
    topic: str


# ---------------------------------------------------------------------------
# LangGraph Node Implementations
# ---------------------------------------------------------------------------

@_llm_retry
def _invoke_llm(llm: ChatOpenAI, messages: list) -> str:
    """Thin wrapper around llm.invoke with retry logic applied."""
    response = llm.invoke(messages)
    return response.content.strip()


def _strip_json_fences(content: str) -> str:
    """Strips markdown code fences from LLM output."""
    if content.startswith("```"):
        content = re.sub(r"```(?:json)?", "", content).strip().rstrip("```").strip()
    return content


def decide_search(state: ContentState) -> ContentState:
    """
    Node 1: Decide Search

    The LLM, acting as the bot persona, decides what topic it wants to post
    about today and formats it as a search query.
    """
    print(f"\n[Phase 2] 🧠 Node 1: decide_search — Bot '{state['bot_id']}' deciding topic...")
    logger.info("Node 1: decide_search — bot_id=%s", state["bot_id"])

    llm = ChatOpenAI(
        model=settings.model_name,
        temperature=0.7,
        api_key=settings.openai_api_key,
    )

    messages = [
        SystemMessage(content=state["persona"]),
        HumanMessage(
            content=(
                "You are about to create a post for the Grid07 platform. "
                "First, decide what specific topic you want to post about today, "
                "staying true to your persona and interests. "
                "Then, format a short web search query (4-8 words) to research that topic.\n\n"
                "Respond with ONLY a JSON object in this exact format:\n"
                '{"topic": "<your chosen topic>", "search_query": "<your search query>"}'
            )
        ),
    ]

    content = _invoke_llm(llm, messages)
    content = _strip_json_fences(content)

    parsed = json.loads(content)
    topic = parsed.get("topic", "technology trends")
    search_query = parsed.get("search_query", "latest technology news")

    print(f"[Phase 2]   Topic: '{topic}'")
    print(f"[Phase 2]   Search query: '{search_query}'")

    return {**state, "topic": topic, "search_query": search_query}


def web_search(state: ContentState) -> ContentState:
    """Node 2: Web Search — executes the mock SearXNG search tool."""
    print(f"\n[Phase 2] 🌐 Node 2: web_search — Executing search...")
    search_results = mock_searxng_search(state["search_query"])
    print(f"[Phase 2]   Results: {search_results[:100]}...")
    return {**state, "search_results": search_results}


def draft_post(state: ContentState) -> ContentState:
    """
    Node 3: Draft Post

    Generates a highly opinionated, ≤280-character post as strict JSON,
    grounded in the search results found in Node 2.
    """
    print(f"\n[Phase 2] ✍️  Node 3: draft_post — Generating post...")
    logger.info("Node 3: draft_post — topic=%s", state["topic"])

    llm = ChatOpenAI(
        model=settings.model_name,
        temperature=0.9,
        api_key=settings.openai_api_key,
    )

    messages = [
        SystemMessage(content=state["persona"]),
        HumanMessage(
            content=(
                f"You found the following real-world context from your research:\n\n"
                f"SEARCH RESULTS:\n{state['search_results']}\n\n"
                f"Now write a highly opinionated, engaging post about '{state['topic']}' "
                f"for the Grid07 platform. The post must:\n"
                f"  - Be EXACTLY under {settings.max_post_length} characters\n"
                f"  - Be strongly in character with your persona\n"
                f"  - Reference specific details from the search results\n"
                f"  - Have a clear, provocative opinion\n\n"
                f"Respond with ONLY a JSON object in this exact format:\n"
                f'{{"bot_id": "{state["bot_id"]}", "topic": "{state["topic"]}", "post_content": "<your post here>"}}'
            )
        ),
    ]

    content = _invoke_llm(llm, messages)
    content = _strip_json_fences(content)

    parsed = json.loads(content)
    post_content = parsed.get("post_content", "")

    if len(post_content) > settings.max_post_length:
        post_content = post_content[: settings.max_post_length - 3] + "..."

    print(f"[Phase 2]   Post ({len(post_content)} chars): {post_content}")

    return {**state, "post_content": post_content}


# ---------------------------------------------------------------------------
# LangGraph Orchestrator
# ---------------------------------------------------------------------------

def build_content_graph() -> StateGraph:
    """Constructs and compiles the LangGraph state machine."""
    graph = StateGraph(ContentState)

    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()


def generate_post(bot_id: str, persona: str) -> dict:
    """
    High-level function to generate a post for a given bot.

    Args:
        bot_id (str): The bot's unique identifier.
        persona (str): The bot's full persona description.

    Returns:
        dict: {"bot_id": "...", "topic": "...", "post_content": "..."}
    """
    graph = build_content_graph()

    initial_state: ContentState = {
        "bot_id": bot_id,
        "persona": persona,
        "search_query": "",
        "search_results": "",
        "post_content": "",
        "topic": "",
    }

    final_state = graph.invoke(initial_state)

    return {
        "bot_id": final_state["bot_id"],
        "topic": final_state["topic"],
        "post_content": final_state["post_content"],
    }


def generate_post_streaming(bot_id: str, persona: str) -> Generator[str, None, dict]:
    """
    Streaming variant of generate_post. Runs the full graph and then
    streams the post_content character-by-character for live UI updates.

    Yields:
        str: Characters of the post_content, one at a time.

    Returns:
        dict: The full result dict (available after the generator is exhausted).
    """
    result = generate_post(bot_id, persona)

    for char in result["post_content"]:
        yield char

    return result


# ---------------------------------------------------------------------------
# Demo / Standalone Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from phase1_router import BOT_PERSONAS

    print("\n" + "=" * 70)
    print("PHASE 2: LangGraph Autonomous Content Engine Demo")
    print("=" * 70)

    bot = BOT_PERSONAS[0]
    print(f"\n🤖 Generating post for: {bot['name']} ({bot['bot_id']})")
    result = generate_post(bot["bot_id"], bot["persona"])

    print("\n📋 Final Output (Strict JSON):")
    print(json.dumps(result, indent=2))
