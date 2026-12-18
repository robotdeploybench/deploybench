"""A registered task version must not change silently (Gymnasium/inspect_evals-style strict versioning).

If this fails you changed something that defines a task (config default or evidence card). Either
revert it, or register the change as a NEW task version (``Name-v1``), add its fingerprint to
the task package as ``FINGERPRINT`` and record the change in the release notes. Never edit the
recorded fingerprint of a released version.
"""

import pytest

import deploybench
from deploybench.core.fingerprint import digest, fingerprint, recorded_fingerprints


@pytest.mark.parametrize("task_id", deploybench.registered_tasks())
def test_registered_task_matches_its_recorded_fingerprint(task_id):
    s = deploybench.spec(task_id)
    if s.config is None:  # test-only tasks registered by other unit tests
        pytest.skip("no config factory")
    rec = recorded_fingerprints()
    assert task_id in rec, f"{task_id} has no recorded fingerprint"
    assert fingerprint(task_id) == rec[task_id], "task definition changed without a version bump"


def test_digest_is_canonical():
    assert digest({"b": 1.0, "a": [1, 2]}) == digest({"a": (1, 2), "b": 1.0000000000001})
    assert digest({"a": 1}) != digest({"a": 2})
