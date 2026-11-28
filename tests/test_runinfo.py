import json

from hybrid_voice_kit.runinfo import run_record

FIELDS = {
    "utc",
    "command",
    "git_sha",
    "git_dirty",
    "python",
    "platform",
    "cpu",
    "cores",
    "ram_mb",
    "gpu",
    "packages",
}


def test_run_record_has_every_field_of_principle_3():
    record = run_record({"numpy": "1.2.3"})

    assert set(record) == FIELDS
    assert isinstance(record["git_dirty"], bool)
    assert record["packages"] == {"numpy": "1.2.3"}


def test_run_record_looks_up_installed_and_missing_packages():
    record = run_record(["numpy", "hybrid-voice-kit-no-such-package"])

    assert record["packages"]["numpy"]
    assert record["packages"]["hybrid-voice-kit-no-such-package"] == "not installed"


def test_run_record_does_not_leak_environment_values(monkeypatch):
    secret = "s3cr3t-value-that-must-not-leak"
    monkeypatch.setenv("HVK_FAKE_SECRET", secret)

    text = json.dumps(run_record({"numpy": "1.2.3"}))

    assert secret not in text


def test_run_record_is_json_serializable_with_no_packages():
    json.dumps(run_record())
