# Phase 1 - vector-based routing
# The idea here is simple: embed each bot persona as a vector, then when
# a new post comes in, see which bot personas are "close" to it in vector space.
# Using ChromaDB for this since it's easy to set up locally without spinning up
# a full pgvector postgres instance.

import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from config import settings

logger = logging.getLogger("grid07.phase1")

# The three bots from the spec + two extras I added (climate and conspiracy)
# because the test cases felt too narrow with just three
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

# singleton - build once, reuse
_collection: chromadb.Collection | None = None


def _build_vector_store() -> chromadb.Collection:
    """Build the in-memory ChromaDB collection and embed all persona docs."""
    if not settings.openai_api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example → .env and fill it in."
        )

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=settings.openai_api_key,
        model_name=settings.embedding_model,
    )

    # NOTE: using in-memory client here. In production you'd swap this for
    # a persistent client pointing at a real pgvector or Chroma server.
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

    print(f"[Phase 1] vector store ready — {len(BOT_PERSONAS)} personas loaded")
    return collection


def _get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        _collection = _build_vector_store()
    return _collection


def reset_collection() -> None:
    """Force a rebuild next call. Mainly useful in tests."""
    global _collection
    _collection = None


# ChromaDB cosine distances are in [0, 2] not [0, 1], so need to convert.
# similarity = 1 - (distance / 2) gives us a clean [0, 1] range.
@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def route_post_to_bots(post_content: str, threshold: float | None = None) -> list[dict]:
    """
    Match a post to bots using cosine similarity. Returns only bots above threshold.
    Pass threshold=0.0 to get scores for all bots (useful for the dashboard chart).
    """
    if threshold is None:
        threshold = settings.similarity_threshold

    if not post_content or not post_content.strip():
        print("[Phase 1] got empty post, skipping")
        return []

    collection = _get_collection()
    results = collection.query(
        query_texts=[post_content],
        n_results=len(BOT_PERSONAS),
        include=["distances", "metadatas"],
    )

    matched = []
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    for bot_id, dist, meta in zip(ids, distances, metadatas):
        score = round(1.0 - (dist / 2.0), 4)
        print(f"[Phase 1]   {meta['name']} ({bot_id}): {score:.4f}")

        if score >= threshold:
            matched.append({"bot_id": bot_id, "name": meta["name"], "similarity_score": score})

    return matched


def get_all_similarity_scores(post_content: str) -> list[dict]:
    """Returns scores for all bots regardless of threshold. Used by the dashboard."""
    return route_post_to_bots(post_content, threshold=0.0)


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

    print("\n" + "=" * 60)
    print("Phase 1 demo — 5 personas")
    print("=" * 60)

    for post in test_posts:
        print(f'\n> "{post}"')
        matched = route_post_to_bots(post)
        if matched:
            for bot in matched:
                print(f"  → {bot['name']} ({bot['bot_id']}) score={bot['similarity_score']}")
        else:
            print(f"  no match above threshold {settings.similarity_threshold}")
