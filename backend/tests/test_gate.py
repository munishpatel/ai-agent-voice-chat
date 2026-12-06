import pytest

from app.core.config import Settings
from app.rag import ConfidenceGate, GateResult, RetrievedDocument


def chunks(*scores: float) -> list[RetrievedDocument]:
    return [RetrievedDocument(id=f"c{i}", content="Text", score=s) for i, s in enumerate(scores)]


def test_no_chunks_is_low_confidence() -> None:
    result = ConfidenceGate(min_score=0.0).assess([])

    assert result == GateResult(decision="low_confidence", top_score=None, reason="no chunks")


def test_default_settings_answer_whenever_there_is_a_chunk() -> None:
    gate = ConfidenceGate.from_settings(
        Settings(_env_file=None, qdrant_url="http://qdrant.test", qdrant_api_key="k")
    )

    assert gate.assess(chunks(0.01, 0.01)).decision == "answer"
    assert gate.assess([]).decision == "low_confidence"


@pytest.mark.parametrize(
    ("scores", "decision"),
    [((0.49,), "low_confidence"), ((0.5,), "answer"), ((0.9, 0.2), "answer")],
    ids=["below", "equal", "above"],
)
def test_min_score(scores: tuple[float, ...], decision: str) -> None:
    result = ConfidenceGate(min_score=0.5).assess(chunks(*scores))

    assert result.decision == decision
    assert result.top_score == max(scores)


def test_uses_the_highest_score_whatever_the_order() -> None:
    result = ConfidenceGate(min_score=0.5).assess(chunks(0.3, 0.7, 0.4))

    assert (result.decision, result.top_score) == ("answer", 0.7)


@pytest.mark.parametrize(
    ("scores", "decision"),
    [
        ((0.52, 0.51), "low_confidence"),  # close race, just above the minimum
        ((0.52, 0.40), "answer"),  # clear winner, just above the minimum
        ((0.80, 0.79), "answer"),  # close race, well above the minimum
        ((0.52,), "answer"),  # one chunk: nothing to compare with
    ],
    ids=["tiny-gap-near-min", "big-gap-near-min", "tiny-gap-far-above", "single-chunk"],
)
def test_tiny_gap_just_above_the_minimum(scores: tuple[float, ...], decision: str) -> None:
    gate = ConfidenceGate(min_score=0.5, min_margin=0.02, margin_band=0.05)

    assert gate.assess(chunks(*scores)).decision == decision


def test_reasons_name_the_numbers() -> None:
    gate = ConfidenceGate(min_score=0.5, min_margin=0.02, margin_band=0.05)

    assert gate.assess(chunks(0.4)).reason == "top score 0.400 is below 0.500"
    assert gate.assess(chunks(0.52, 0.51)).reason == (
        "top two scores are only 0.010 apart and top score 0.520 is within 0.050 of 0.500"
    )
    assert gate.assess(chunks(0.9)).reason == "top score 0.900 meets 0.500"


def test_from_settings_reads_all_thresholds() -> None:
    settings = Settings(
        _env_file=None,
        qdrant_url="http://qdrant.test",
        qdrant_api_key="k",
        retrieval_min_score=0.5,
        retrieval_min_margin=0.02,
        retrieval_margin_band=0.05,
    )

    assert ConfidenceGate.from_settings(settings).assess(chunks(0.52, 0.51)).decision == (
        "low_confidence"
    )
