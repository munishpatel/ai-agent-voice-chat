from collections.abc import Sequence
from typing import Literal, Self

from pydantic import BaseModel

from app.core.config import Settings
from app.rag.base import RetrievedDocument


class GateResult(BaseModel):
    decision: Literal["answer", "low_confidence"]
    top_score: float | None
    reason: str


class ConfidenceGate:
    """Decides whether retrieved chunks are good enough to answer from.

    Low confidence when there are no chunks, when the top score is below `min_score`, or
    when the top two scores are within `min_margin` of each other and the top score is
    within `margin_band` above `min_score`. A threshold of 0.0 disables its check.
    """

    def __init__(self, min_score: float, min_margin: float = 0.0, margin_band: float = 0.0):
        self._min_score = min_score
        self._min_margin = min_margin
        self._margin_band = margin_band

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            settings.retrieval_min_score,
            settings.retrieval_min_margin,
            settings.retrieval_margin_band,
        )

    def assess(self, chunks: Sequence[RetrievedDocument]) -> GateResult:
        if not chunks:
            return GateResult(decision="low_confidence", top_score=None, reason="no chunks")

        scores = sorted((chunk.score for chunk in chunks), reverse=True)
        top = scores[0]

        if top < self._min_score:
            return self._low(top, f"top score {top:.3f} is below {self._min_score:.3f}")

        if len(scores) > 1:
            margin = top - scores[1]
            if margin < self._min_margin and top < self._min_score + self._margin_band:
                return self._low(
                    top,
                    f"top two scores are only {margin:.3f} apart and top score {top:.3f} "
                    f"is within {self._margin_band:.3f} of {self._min_score:.3f}",
                )

        return GateResult(
            decision="answer",
            top_score=top,
            reason=f"top score {top:.3f} meets {self._min_score:.3f}",
        )

    @staticmethod
    def _low(top: float, reason: str) -> GateResult:
        return GateResult(decision="low_confidence", top_score=top, reason=reason)
