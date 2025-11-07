from __future__ import annotations

from typing import Iterable, List, Tuple

from ..state import InsightComputation, InsightGraphState


class InsightValidator:
    def validate(
        self, state: InsightGraphState, computations: Iterable[InsightComputation]
    ) -> Tuple[List[InsightComputation], List[str]]:
        valid: List[InsightComputation] = []
        issues: List[str] = []
        for computation in computations:
            if computation.result is None:
                issues.append(
                    f"{computation.name} missing result: {computation.rationale or 'no rationale'}"
                )
                continue
            valid.append(computation)
        if not valid:
            issues.append("No computations passed validation.")
        return valid, issues
