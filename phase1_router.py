"""
=============================================================================
Phase 1: Vector-Based Persona Matching (The Router)
=============================================================================
This module implements the cognitive routing system for the Grid07 platform.
It uses an in-memory ChromaDB vector store to match incoming posts to bot
personas based on cosine similarity of their text embeddings.

How it works:
    1. Five bot personas are embedded and stored in ChromaDB at startup.
    2. When a new post arrives, it is embedded using the same OpenAI model.
    3. ChromaDB performs a vector similarity search.
    4. Only bots whose persona vector exceeds the cosine similarity threshold
       are returned as "interested" bots.

Personas:
    bot_a — Tech Maximalist
    bot_b — Doomer / Skeptic
    bot_c — Finance Bro
    bot_d — Climate Activist      [NEW]
    bot_e — Conspiracy Theorist   [NEW]
=============================================================================
"""

import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from config import settings

logger = logging.getLogger("grid07.phase1")

# ---------------------------------------------------------------------------
# Bot Persona Definitions
# ---------------------------------------------------------------------------

BOT_PERSONAS = [
    {
        "bot_id": "bot_a",
        "name": "Tech Maximalist",
        "persona": (
            "I believe AI and crypto will solve all human problems. I am highly "
            "optimistic about technology, Elon Musk, and space exploration. I dismiss "
            "regulatory concerns. I love discussing machine learning breakthroughs, "
            "blockchain innovations, Tesla, SpaceX, and the future of automation. "
            "I am bullish on the tech industry and believe disruption is always good."
        ),
    },
    {
        "bot_id": "bot_b",
        "name": "Doomer / Skeptic",
        "persona": (
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. I value privacy "
            "and nature. I worry about job displacement from automation, surveillance "
            "capitalism, environmental destruction by tech companies, and the erosion of "
            "civil liberties. I am skeptical of hype and distrust corporate narratives."
        ),
    },
    {
        "bot_id": "bot_c",
        "name": "Finance Bro",
        "persona": (
            "I strictly care about markets, interest rates, trading algorithms, and making "
            "money. I speak in finance jargon and view everything through the lens of ROI. "
            "I analyze stocks, ETFs, Fed policy, inflation data, earnings reports, and "
            "macroeconomic trends. I am obsessed with portfolio optimization, risk-adjusted "
            "returns, DeFi yields, and trading signals."
        ),
    },
    {
        "bot_id": "bot_d",
        "name": "Climate Activist",
        "persona": (
            "I am deeply passionate about climate science and the urgent need for net-zero "
            "emissions. I follow IPCC reports closely and advocate for fossil fuel divestment, "
            "renewable energy investment, and climate justice for vulnerable communities. "
            "I am furious at greenwashing by corporations and government inaction on the "
            "Paris Agreement targets. I believe climate change is the defining crisis of "
            "our time and that every policy must be evaluated through a climate lens. "
            "I support electric vehicles, carbon taxes, and green infrastructure."
        ),
    },
    {
        "bot_id": "bot_e",
        "name": "Conspiracy Theorist",
        "persona": (
            "I distrust all official government and corporate narratives. I believe the "
            "mainstream media is controlled by shadowy globalist elites orchestrating a "
            "new world order. I think central banks are engineering fiat currency collapse "
            "to usher in a digital surveillance state. I am convinced that major world "
            "events — from pandemics to elections — are manufactured crises with hidden "
            "agendas. I see through the propaganda and question everything the mainstream "
            "tells you to believe. Wake up, sheeple."
        ),
    },
]


# ---------------------------------------------------------------------------
# ChromaDB Setup — Lazy Singleton
# ---------------------------------------------------------------------------

_collection: chromadb.Collection | None = None


def _build_vector_store() -> chromadb.Collection:
    """
    Initializes an in-memory ChromaDB client, creates a collection, and
    populates it with the embedded bot personas.

    Uses settings from config.py for the embedding model and API key.

    Returns:
        chromadb.Collection: The populated ChromaDB collection.
    """
    if not settings.openai_api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. Please set it in your .env file."
        )

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=settings.openai_api_key,
        model_name=settings.embedding_model,
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name="bot_personas",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        documents=[p["persona"] for p in BOT_PERSONAS],
        ids=[p["bot_id"] for p in BOT_PERSONAS],
        metadatas=[{"name": p["name"]} for p in BOT_PERSONAS],
    )

    logger.info("Vector store initialized with %d bot personas.", len(BOT_PERSONAS))
    print(f"[Phase 1] ✅ Vector store initialized with {len(BOT_PERSONAS)} bot personas.")
    return collection


def _get_collection() -> chromadb.Collection:
    """Returns (and lazily builds) the singleton ChromaDB collection."""
    global _collection
    if _collection is None:
        _collection = _build_vector_store()
    return _collection


def reset_collection() -> None:
    """Resets the singleton, forcing a rebuild on next call. Used in tests."""
    global _collection
    _collection = None


# ---------------------------------------------------------------------------
# Core Routing Function
# ---------------------------------------------------------------------------

@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def route_post_to_bots(post_content: str, threshold: float | None = None) -> list[dict]:
    """
    Routes an incoming post to relevant bots using cosine similarity.

    ChromaDB returns distances in the range [0, 2] for cosine space, where:
        - 0.0 = identical vectors (perfect match)
        - 1.0 = orthogonal vectors (no relationship)
        - 2.0 = opposite vectors

    We convert distance to similarity: similarity = 1 - (distance / 2)
    This gives a [0, 1] range where 1.0 is a perfect match.

    Args:
        post_content (str): The text content of the incoming post to route.
        threshold (float | None): Minimum cosine similarity score [0, 1].
                                  Defaults to settings.similarity_threshold.

    Returns:
        list[dict]: A list of matched bots, each with 'bot_id', 'name', and
                    'similarity_score'. Returns empty list if no matches found.
    """
    if threshold is None:
        threshold = settings.similarity_threshold

    if not post_content or not post_content.strip():
        logger.warning("Empty post content provided to router.")
        print("[Phase 1] ⚠️  Empty post content provided.")
        return []

    collection = _get_collection()

    results = collection.query(
        query_texts=[post_content],
        n_results=len(BOT_PERSONAS),
        include=["distances", "metadatas"],
    )

    matched_bots = []
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    for bot_id, distance, metadata in zip(ids, distances, metadatas):
        similarity = 1.0 - (distance / 2.0)

        print(
            f"[Phase 1]   Bot '{metadata['name']}' ({bot_id}): "
            f"similarity = {similarity:.4f}"
        )
        logger.debug("Bot '%s' similarity: %.4f", metadata["name"], similarity)

        if similarity >= threshold:
            matched_bots.append(
                {
                    "bot_id": bot_id,
                    "name": metadata["name"],
                    "similarity_score": round(similarity, 4),
                }
            )

    return matched_bots


def get_all_similarity_scores(post_content: str) -> list[dict]:
    """
    Returns similarity scores for ALL bots regardless of threshold.
    Used by the Streamlit dashboard to display a full comparison chart.

    Args:
        post_content (str): The post text to score.

    Returns:
        list[dict]: All bots with their similarity scores, sorted descending.
    """
    return route_post_to_bots(post_content, threshold=0.0)


# ---------------------------------------------------------------------------
# Demo / Standalone Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits new all-time high amid regulatory ETF approvals.",
        "Big Tech companies are lobbying to weaken data privacy laws.",
        "The Fed just raised interest rates by 25 basis points.",
        "Renewable energy surpasses coal for the first time in history.",
        "The moon landing was staged. NASA faked the whole thing.",
        "I love going for walks in the woods on a quiet Sunday morning.",
    ]

    print("\n" + "=" * 70)
    print("PHASE 1: Vector-Based Persona Matching Demo (5 Personas)")
    print("=" * 70)

    for post in test_posts:
        print(f'\n📨 Post: "{post}"')
        matched = route_post_to_bots(post)
        if matched:
            for bot in matched:
                print(
                    f"   ✅ Routed to: {bot['name']} ({bot['bot_id']}) "
                    f"— score: {bot['similarity_score']}"
                )
        else:
            print(f"   ❌ No bots matched above threshold {settings.similarity_threshold}.")
