from dqn.envs import TerminationReason
from dqn.training.rollout import EpisodeRecord, summarize


def _record(return_: float, length: int, reason: TerminationReason, terminated: bool, truncated: bool):
    return EpisodeRecord(
        seed=0,
        return_=return_,
        length=length,
        reason=reason,
        terminated=terminated,
        truncated=truncated,
    )


def test_summary_counts_termination_and_truncation() -> None:
    records = (
        _record(500.0, 500, TerminationReason.TIME_LIMIT, False, True),
        _record(12.0, 12, TerminationReason.ANGLE, True, False),
        _record(20.0, 20, TerminationReason.POSITION, True, False),
    )
    stats = summarize(records)
    assert stats.termination_counts["time_limit"] == 1
    assert stats.termination_counts["angle"] == 1
    assert stats.termination_counts["position"] == 1
    assert stats.truncated_count == 1
    assert stats.mean == 177.33333333333334


def test_summary_rates() -> None:
    records = (
        _record(500.0, 500, TerminationReason.TIME_LIMIT, False, True),
        _record(100.0, 100, TerminationReason.ANGLE, True, False),
    )
    stats = summarize(records)
    assert stats.full_horizon_rate == 0.5
    assert stats.success_rate == 0.5
