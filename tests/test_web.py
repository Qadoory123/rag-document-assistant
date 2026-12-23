from fastapi.testclient import TestClient

from src.engine import RagEngine
from src.loader import BOOKS, Chapter
from src.web import create_app


def make_client() -> TestClient:
    chapters = [
        Chapter(
            BOOKS[0],
            "Chapter I",
            "Down the Rabbit-Hole",
            "Alice saw a White Rabbit with pink eyes run close by her. "
            "The Rabbit took a watch out of its waistcoat pocket. "
            "Alice followed the Rabbit down the rabbit hole without thinking. "
            "She fell down a very deep well lined with cupboards and bookshelves.",
        ),
        Chapter(
            BOOKS[1],
            "Chapter IX",
            "The Morlocks",
            "The Morlocks were ape-like creatures who lived underground. "
            "They feared the light and came out only at night. "
            "The Eloi lived above ground in great halls and ate fruit.",
        ),
        Chapter(
            BOOKS[2],
            "Chapter 5",
            "",
            "Victor Frankenstein assembled his creature from dead body parts. "
            "On a dreary night of November he saw the creature open its dull "
            "yellow eye. He rushed out of the room in horror.",
        ),
    ]
    return TestClient(create_app(RagEngine.from_chapters(chapters)))


def test_home_page_serves_the_ui():
    response = make_client().get("/")
    assert response.status_code == 200
    assert "RAG Document Assistant" in response.text


def test_health_and_stats():
    client = make_client()
    health = client.get("/api/health").json()
    assert health == {"status": "ok", "engine_loaded": True}
    stats = client.get("/api/stats").json()
    assert stats["books"] == 3
    assert stats["chunks"] >= 3


def test_ask_in_search_mode_returns_sources():
    response = make_client().post(
        "/api/ask",
        json={"question": "Who are the Morlocks who live underground?",
              "agent": False},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "search"
    assert data["sources"]
    assert data["sources"][0]["book"] == "The Time Machine"
    assert data["citations"]


def test_ask_in_agent_mode_returns_steps():
    response = make_client().post(
        "/api/ask",
        json={"question": "Why did Alice follow the White Rabbit, "
                          "and calculate 191 + 234 + 543?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "agent"
    tools = [step["tool"] for step in data["steps"]]
    assert "search_documents" in tools
    assert "calculator" in tools
    assert "968" in data["answer"]


def test_ask_rejects_empty_and_oversized_questions():
    client = make_client()
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post(
        "/api/ask", json={"question": "x" * 501}
    ).status_code == 422
    assert client.post(
        "/api/ask", json={"question": "hi", "k": 99}
    ).status_code == 422
