"""
=============================================================================
tests/test_phase1.py — Unit Tests for Phase 1: Vector-Based Persona Router
=============================================================================
All LLM/API calls are mocked using unittest.mock so NO OpenAI API key
is required to run this test suite.

Run with:
    pytest tests/test_phase1.py -v
=============================================================================
"""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the ChromaDB singleton before each test to avoid state leakage."""
    from phase1_router import reset_collection
    reset_collection()
    yield
    reset_collection()


@pytest.fixture
def mock_collection():
    """
    Returns a mock ChromaDB collection that simulates similarity query results.
    Similarity values are returned as distances in [0, 2] cosine space.
    Distance 0.18 → similarity 0.91 (high match)
    Distance 0.32 → similarity 0.84 (below 0.85 threshold)
    Distance 0.60 → similarity 0.70 (low match)
    """
    collection = MagicMock()
    collection.query.return_value = {
        "ids": [["bot_a", "bot_b", "bot_c", "bot_d", "bot_e"]],
        "distances": [[0.18, 0.32, 0.60, 0.70, 0.80]],
        "metadatas": [[
            {"name": "Tech Maximalist"},
            {"name": "Doomer / Skeptic"},
            {"name": "Finance Bro"},
            {"name": "Climate Activist"},
            {"name": "Conspiracy Theorist"},
        ]],
    }
    return collection


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBotPersonasDefinition:
    """Tests for the BOT_PERSONAS constant."""

    def test_five_personas_defined(self):
        """Verify exactly 5 bot personas are defined."""
        from phase1_router import BOT_PERSONAS
        assert len(BOT_PERSONAS) == 5

    def test_all_personas_have_required_keys(self):
        """Each persona must have bot_id, name, and persona fields."""
        from phase1_router import BOT_PERSONAS
        for persona in BOT_PERSONAS:
            assert "bot_id" in persona
            assert "name" in persona
            assert "persona" in persona

    def test_new_personas_present(self):
        """Verify Climate Activist and Conspiracy Theorist are included."""
        from phase1_router import BOT_PERSONAS
        bot_ids = [p["bot_id"] for p in BOT_PERSONAS]
        assert "bot_d" in bot_ids, "Climate Activist (bot_d) missing"
        assert "bot_e" in bot_ids, "Conspiracy Theorist (bot_e) missing"

    def test_persona_descriptions_non_empty(self):
        """All persona strings must be non-empty."""
        from phase1_router import BOT_PERSONAS
        for persona in BOT_PERSONAS:
            assert len(persona["persona"].strip()) > 50, (
                f"Persona for {persona['bot_id']} is too short."
            )

    def test_bot_ids_are_unique(self):
        """Bot IDs must be unique."""
        from phase1_router import BOT_PERSONAS
        bot_ids = [p["bot_id"] for p in BOT_PERSONAS]
        assert len(bot_ids) == len(set(bot_ids)), "Duplicate bot_ids detected!"


class TestRoutePostToBots:
    """Tests for the route_post_to_bots() function."""

    def test_empty_post_returns_empty_list(self):
        """An empty post should return an empty list without calling ChromaDB."""
        from phase1_router import route_post_to_bots
        result = route_post_to_bots("")
        assert result == []

    def test_whitespace_only_post_returns_empty_list(self):
        """A whitespace-only string should also return an empty list."""
        from phase1_router import route_post_to_bots
        result = route_post_to_bots("   \n\t  ")
        assert result == []

    def test_threshold_filters_correctly(self, mock_collection):
        """Only bots above the threshold should appear in results."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import route_post_to_bots, reset_collection
            reset_collection()  # Force rebuild with mock

            results = route_post_to_bots("AI revolution is here", threshold=0.85)

        # bot_a (similarity 0.91) should match; bot_b (0.84) should NOT
        matched_ids = [r["bot_id"] for r in results]
        assert "bot_a" in matched_ids
        assert "bot_b" not in matched_ids
        assert "bot_c" not in matched_ids

    def test_zero_threshold_returns_all_bots(self, mock_collection):
        """A threshold of 0.0 should return all 5 bots."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import route_post_to_bots, reset_collection
            reset_collection()

            results = route_post_to_bots("anything", threshold=0.0)

        assert len(results) == 5

    def test_similarity_scores_in_valid_range(self, mock_collection):
        """All returned similarity scores must be between 0.0 and 1.0."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import get_all_similarity_scores, reset_collection
            reset_collection()

            results = get_all_similarity_scores("test post")

        for r in results:
            assert 0.0 <= r["similarity_score"] <= 1.0, (
                f"Score out of range for {r['bot_id']}: {r['similarity_score']}"
            )

    def test_return_type_is_list_of_dicts(self, mock_collection):
        """Return type must be a list of dicts with required keys."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import route_post_to_bots, reset_collection
            reset_collection()

            results = route_post_to_bots("test", threshold=0.0)

        assert isinstance(results, list)
        for item in results:
            assert isinstance(item, dict)
            assert "bot_id" in item
            assert "name" in item
            assert "similarity_score" in item

    def test_scores_are_rounded_to_4_decimals(self, mock_collection):
        """Similarity scores should be rounded to 4 decimal places."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import get_all_similarity_scores, reset_collection
            reset_collection()

            results = get_all_similarity_scores("check rounding")

        for r in results:
            score = r["similarity_score"]
            assert score == round(score, 4)


class TestGetAllSimilarityScores:
    """Tests for the get_all_similarity_scores() helper."""

    def test_returns_all_personas(self, mock_collection):
        """Should return scores for all defined personas."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import get_all_similarity_scores, BOT_PERSONAS, reset_collection
            reset_collection()

            results = get_all_similarity_scores("some post")

        assert len(results) == len(BOT_PERSONAS)

    def test_never_raises_for_valid_input(self, mock_collection):
        """Should not raise any exception for valid string input."""
        with patch("phase1_router._build_vector_store", return_value=mock_collection):
            from phase1_router import get_all_similarity_scores, reset_collection
            reset_collection()

            try:
                get_all_similarity_scores("perfectly valid post content")
            except Exception as e:
                pytest.fail(f"Unexpected exception raised: {e}")
