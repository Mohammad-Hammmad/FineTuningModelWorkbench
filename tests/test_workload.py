from benchmark.workload import Workload, DEFAULT_WORKLOAD


def test_default_workload_is_fixed_and_deterministic():
    w = DEFAULT_WORKLOAD
    assert isinstance(w, Workload)
    assert w.max_new_tokens == 256
    assert w.n_threads == 4
    assert w.n_runs == 3
    assert w.temperature == 0.0
    # Prompt must be a non-trivial fixed string (byte-identical every run)
    assert isinstance(w.prompt, str)
    assert len(w.prompt) > 300
    assert Workload().prompt == w.prompt  # construction is deterministic


def test_workload_is_frozen():
    import dataclasses
    import pytest
    w = Workload()
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.max_new_tokens = 1  # type: ignore[misc]
