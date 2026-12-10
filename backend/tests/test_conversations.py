import asyncio

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import LangGraphOrchestrator
from app.api.deps import get_orchestrator
from app.rag import ConfidenceGate, RetrievedDocument, Retriever
from tests.conftest import FakeChatModel, FakeVectorStore, make_message
from tests.test_chat_stream import StreamingChatModel, parse_sse

REFUND_ARTICLE = RetrievedDocument(
    id="chunk-1",
    content="Annual plans can be refunded within 14 days. Monthly plans are not refundable.",
    score=0.9,
    metadata={"doc_id": "refund-policy", "section": "Refund window", "tiers": ["pro"]},
)


def use(client: TestClient, llm: FakeChatModel, history_turns: int = 10) -> LangGraphOrchestrator:
    retriever = Retriever(FakeVectorStore([REFUND_ARTICLE]), default_k=4)
    orchestrator = LangGraphOrchestrator(retriever, ConfidenceGate(0.0), llm, history_turns)
    client.app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    return orchestrator


def chat(client: TestClient, message: str, conversation_id: str = "c1") -> str:
    response = client.post(
        "/api/chat", json={"message": message, "conversation_id": conversation_id}
    )
    assert response.status_code == 200
    return response.json()["reply"]


def test_second_turn_sees_the_first(client: TestClient) -> None:
    llm = FakeChatModel(
        responses=[
            make_message("Annual plans can be refunded within 14 days."),
            make_message("No: monthly plans aren't refundable, unlike annual ones."),
        ]
    )
    use(client, llm)

    chat(client, "Can I get a refund on an annual plan?")
    chat(client, "What about the monthly one?")

    history = llm.requests[1][1:]  # skip the system prompt
    assert [type(m) for m in history] == [HumanMessage, AIMessage, HumanMessage]
    assert history[0].content.endswith("Can I get a refund on an annual plan?")
    assert history[1].text == "Annual plans can be refunded within 14 days."
    assert history[2].content.endswith("What about the monthly one?")


def test_history_endpoint_returns_the_conversation_as_the_user_saw_it(
    client: TestClient,
) -> None:
    llm = FakeChatModel(
        responses=[
            make_message("Within 14 days [refund-policy > Refund window]."),
            make_message("I don't have that information."),
        ]
    )
    orchestrator = use(client, llm)
    chat(client, "Can I get a refund on an annual plan?")
    orchestrator._gate = ConfidenceGate(min_score=0.95)  # the next turn is low confidence
    chat(client, "Is it HIPAA compliant?")

    response = client.get("/api/conversations/c1")

    assert response.status_code == 200
    assert response.json() == [
        {"role": "user", "text": "Can I get a refund on an annual plan?", "citations": []},
        {
            "role": "assistant",
            "text": "Within 14 days [refund-policy > Refund window].",
            "citations": [{"doc_id": "refund-policy", "section": "Refund window", "score": 0.9}],
        },
        {"role": "user", "text": "Is it HIPAA compliant?", "citations": []},
        {"role": "assistant", "text": "I don't have that information.", "citations": []},
    ]


def test_history_includes_streamed_turns(client: TestClient) -> None:
    llm = StreamingChatModel(responses=[], pieces=["Within ", "14 days."])
    use(client, llm)
    response = client.post(
        "/api/chat/stream", json={"message": "Refunds?", "conversation_id": "s1"}
    )
    assert parse_sse(response.text)[-1][0] == "done"

    history = client.get("/api/conversations/s1").json()

    assert [(m["role"], m["text"]) for m in history] == [
        ("user", "Refunds?"),
        ("assistant", "Within 14 days."),
    ]
    assert history[1]["citations"][0]["doc_id"] == "refund-policy"


def test_unknown_conversation_is_empty(client: TestClient) -> None:
    use(client, FakeChatModel(responses=[]))

    response = client.get("/api/conversations/never-seen")

    assert response.status_code == 200
    assert response.json() == []


def test_only_the_last_turns_are_sent_to_the_model(client: TestClient) -> None:
    llm = FakeChatModel(responses=[make_message(f"Answer {i}") for i in range(1, 4)])
    orchestrator = use(client, llm, history_turns=2)

    for i in range(1, 4):
        chat(client, f"Question {i}")

    sent = llm.requests[2][1:]  # the third request, without the system prompt
    assert [type(m) for m in sent] == [HumanMessage, AIMessage, HumanMessage]
    assert sent[0].content.endswith("Question 2")
    assert sent[1].text == "Answer 2"
    assert sent[2].content.endswith("Question 3")
    # The full conversation is still stored.
    assert len(asyncio.run(orchestrator.history("c1"))) == 6
