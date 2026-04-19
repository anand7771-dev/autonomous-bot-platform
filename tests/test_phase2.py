"""
=============================================================================
tests/test_phase2.py — Unit Tests for Phase 2: LangGraph Content Engine
=============================================================================
All OpenAI API calls are mocked using unittest.mock so NO API key is needed.

Run with:
    pytest tests/test_phase2.py -v
=============================================================================
"""

import sys
import os
import json
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Mock Helpers
# ---------------------------------------------------------------------------

def _make_llm_response(content: str) -> MagicMock:
    """Creates a mock LLM response object with .content attribute."""
    mock_response = MagicMock()
    mock_response.content = content
    return mock_response


# ---------------------------------------------------------------------------
# Tests: mock_searxng_search
# ---------------------------------------------------------------------------

class TestMockSearxngSearch:
    """Tests for the keyword-based mock search function."""

    def test_crypto_keyword_returns_crypto_results(self):
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("crypto market update")
        assert result == MOCK_SEARCH_RESULTS["crypto"]

    def test_bitcoin_keyword_returns_bitcoin_results(self):
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("latest bitcoin price")
        assert result == MOCK_SEARCH_RESULTS["bitcoin"]

    def test_ai_keyword_returns_ai_results(self):
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("AI breakthroughs this week")
        assert result == MOCK_SEARCH_RESULTS["ai"]

    def test_climate_keyword_returns_climate_results(self):
        """New climate keyword should match correctly."""
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("climate change latest news")
        assert result == MOCK_SEARCH_RESULTS["climate"]

    def test_conspiracy_keyword_returns_conspiracy_results(self):
        """New conspiracy keyword should match correctly."""
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("conspiracy theories going viral")
        assert result == MOCK_SEARCH_RESULTS["conspiracy"]

    def test_unknown_keyword_returns_default(self):
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("something completely unrelated xyz123")
        assert result == MOCK_SEARCH_RESULTS["default"]

    def test_case_insensitive_matching(self):
        """Keyword matching should be case-insensitive."""
        from phase2_langgraph import mock_searxng_search, MOCK_SEARCH_RESULTS
        result = mock_searxng_search("CRYPTO MARKETS ARE BOOMING")
        assert result == MOCK_SEARCH_RESULTS["crypto"]

    def test_all_registered_keywords_exist_in_results(self):
        """Verify MOCK_SEARCH_RESULTS contains all expected keywords."""
        from phase2_langgraph import MOCK_SEARCH_RESULTS
        required_keywords = {
            "crypto", "bitcoin", "ai", "regulation", "markets",
            "interest rates", "technology", "privacy", "climate",
            "environment", "conspiracy", "election", "default",
        }
        for keyword in required_keywords:
            assert keyword in MOCK_SEARCH_RESULTS, f"Missing keyword: '{keyword}'"


# ---------------------------------------------------------------------------
# Tests: ContentState TypedDict
# ---------------------------------------------------------------------------

class TestContentState:
    """Tests for the ContentState TypedDict schema."""

    def test_content_state_has_required_fields(self):
        from phase2_langgraph import ContentState
        annotations = ContentState.__annotations__
        required = {"bot_id", "persona", "search_query", "search_results", "post_content", "topic"}
        for field in required:
            assert field in annotations, f"Missing field: {field}"

    def test_content_state_can_be_instantiated(self):
        from phase2_langgraph import ContentState
        state: ContentState = {
            "bot_id": "bot_a",
            "persona": "I am a tech maximalist.",
            "search_query": "",
            "search_results": "",
            "post_content": "",
            "topic": "",
        }
        assert state["bot_id"] == "bot_a"


# ---------------------------------------------------------------------------
# Tests: Graph Node — decide_search
# ---------------------------------------------------------------------------

class TestDecideSearchNode:
    """Tests for the decide_search LangGraph node."""

    def test_decide_search_updates_topic_and_query(self):
        """decide_search should populate topic and search_query in state."""
        mock_llm_output = json.dumps({
            "topic": "AI developer tools",
            "search_query": "AI coding assistants replacing developers 2024"
        })

        with patch("phase2_langgraph._invoke_llm", return_value=mock_llm_output):
            from phase2_langgraph import decide_search, ContentState
            state: ContentState = {
                "bot_id": "bot_a",
                "persona": "Tech persona",
                "search_query": "",
                "search_results": "",
                "post_content": "",
                "topic": "",
            }
            result = decide_search(state)

        assert result["topic"] == "AI developer tools"
        assert result["search_query"] == "AI coding assistants replacing developers 2024"

    def test_decide_search_uses_fallback_on_missing_keys(self):
        """decide_search should use fallback values if JSON keys are missing."""
        mock_llm_output = json.dumps({})  # Empty JSON

        with patch("phase2_langgraph._invoke_llm", return_value=mock_llm_output):
            from phase2_langgraph import decide_search, ContentState
            state: ContentState = {
                "bot_id": "bot_a",
                "persona": "Tech persona",
                "search_query": "",
                "search_results": "",
                "post_content": "",
                "topic": "",
            }
            result = decide_search(state)

        assert result["topic"] == "technology trends"
        assert result["search_query"] == "latest technology news"


# ---------------------------------------------------------------------------
# Tests: Graph Node — draft_post
# ---------------------------------------------------------------------------

class TestDraftPostNode:
    """Tests for the draft_post LangGraph node."""

    def test_draft_post_enforces_max_length(self):
        """Posts longer than max_post_length should be truncated."""
        long_post = "A" * 400  # 400 chars, way over the 280 limit
        mock_llm_output = json.dumps({
            "bot_id": "bot_a",
            "topic": "AI",
            "post_content": long_post,
        })

        with patch("phase2_langgraph._invoke_llm", return_value=mock_llm_output):
            from phase2_langgraph import draft_post, ContentState
            from config import settings
            state: ContentState = {
                "bot_id": "bot_a",
                "persona": "Tech persona",
                "search_query": "ai news",
                "search_results": "Some context.",
                "post_content": "",
                "topic": "AI",
            }
            result = draft_post(state)

        assert len(result["post_content"]) <= settings.max_post_length

    def test_draft_post_preserves_short_content(self):
        """Posts under the limit should not be truncated."""
        short_post = "AI is changing everything. Build or be left behind. 🚀"
        mock_llm_output = json.dumps({
            "bot_id": "bot_a",
            "topic": "AI",
            "post_content": short_post,
        })

        with patch("phase2_langgraph._invoke_llm", return_value=mock_llm_output):
            from phase2_langgraph import draft_post, ContentState
            state: ContentState = {
                "bot_id": "bot_a",
                "persona": "Tech",
                "search_query": "ai news",
                "search_results": "Context.",
                "post_content": "",
                "topic": "AI",
            }
            result = draft_post(state)

        assert result["post_content"] == short_post

    def test_draft_post_truncation_adds_ellipsis(self):
        """Truncated posts should end with '...'."""
        long_post = "B" * 400
        mock_llm_output = json.dumps({"bot_id": "bot_a", "topic": "X", "post_content": long_post})

        with patch("phase2_langgraph._invoke_llm", return_value=mock_llm_output):
            from phase2_langgraph import draft_post, ContentState
            state: ContentState = {
                "bot_id": "bot_a", "persona": "p", "search_query": "q",
                "search_results": "r", "post_content": "", "topic": "X",
            }
            result = draft_post(state)

        assert result["post_content"].endswith("...")


# ---------------------------------------------------------------------------
# Tests: LangGraph Graph Structure
# ---------------------------------------------------------------------------

class TestLangGraphStructure:
    """Tests for the LangGraph graph topology."""

    def test_graph_compiles_without_error(self):
        """build_content_graph() should compile without raising exceptions."""
        from phase2_langgraph import build_content_graph
        try:
            graph = build_content_graph()
            assert graph is not None
        except Exception as e:
            pytest.fail(f"build_content_graph() raised unexpectedly: {e}")

    def test_graph_has_correct_nodes(self):
        """Compiled graph should contain all 3 expected nodes."""
        from phase2_langgraph import build_content_graph
        graph = build_content_graph()
        # Access the underlying graph nodes (LangGraph compiled graphs expose this)
        nodes = graph.nodes
        assert "decide_search" in nodes
        assert "web_search" in nodes
        assert "draft_post" in nodes


# ---------------------------------------------------------------------------
# Tests: generate_post End-to-End (fully mocked)
# ---------------------------------------------------------------------------

class TestGeneratePost:
    """Integration tests for generate_post() with fully mocked LLM."""

    def test_generate_post_returns_required_keys(self):
        """The output dict must contain bot_id, topic, and post_content."""
        decide_response = json.dumps({"topic": "crypto", "search_query": "bitcoin news"})
        draft_response = json.dumps({
            "bot_id": "bot_a",
            "topic": "crypto",
            "post_content": "Bitcoin to the moon! 🚀",
        })

        call_count = {"n": 0}

        def mock_invoke(llm, messages):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return decide_response
            return draft_response

        with patch("phase2_langgraph._invoke_llm", side_effect=mock_invoke):
            from phase2_langgraph import generate_post
            result = generate_post("bot_a", "Tech persona")

        assert "bot_id" in result
        assert "topic" in result
        assert "post_content" in result

    def test_generate_post_bot_id_matches_input(self):
        """The returned bot_id should match what was passed in."""
        decide_response = json.dumps({"topic": "markets", "search_query": "stock market news"})
        draft_response = json.dumps({
            "bot_id": "bot_c",
            "topic": "markets",
            "post_content": "S&P smashing records. Buy the dip. 📈",
        })

        call_count = {"n": 0}

        def mock_invoke(llm, messages):
            call_count["n"] += 1
            return decide_response if call_count["n"] == 1 else draft_response

        with patch("phase2_langgraph._invoke_llm", side_effect=mock_invoke):
            from phase2_langgraph import generate_post
            result = generate_post("bot_c", "Finance Bro persona")

        assert result["bot_id"] == "bot_c"
