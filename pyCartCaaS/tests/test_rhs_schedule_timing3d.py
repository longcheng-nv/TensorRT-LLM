from pycartcaas.core3d.rhs_schedule_timing import StageSchedule


class Measurement:
    def __init__(self, ms, ready=True):
        self.ms, self.ready = ms, ready

    def query(self):
        return self.ready

    def elapsed_time(self, end):
        assert end.query()
        return self.ms


def test_expensive_jit_is_excluded_and_schedules_retested():
    stage = StageSchedule()
    observed = []
    for _ in range(45):
        whole = stage.choose()
        observed.append(whole)
        sample = Measurement((6. if whole else 14.) if stage.seen[whole] else (900. if whole else 700.))
        stage.pending.append((whole, sample, sample))
    info = stage.metadata()
    assert info["whole"] and info["median_ms"] == [14., 6.]
    assert 1 < sum(not v for v in observed[12:]) < 5


def test_incomplete_measurement_never_blocks_or_affects_decision():
    stage = StageSchedule()
    pending = Measurement(3., False)
    stage.pending.append((False, pending, pending))
    stage.choose()
    assert stage.seen == [0, 0] and len(stage.pending) == 1
    pending.ready = True
    stage.choose()
    assert stage.seen == [1, 0] and not stage.pending
