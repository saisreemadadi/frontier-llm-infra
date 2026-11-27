import io
import json

from frontier_llm.common.jsonlog import get_logger


def test_emits_parseable_json_with_fields():
    buf = io.StringIO()
    log = get_logger("test_jsonlog_unique", stream=buf)
    log.info("hello", extra={"fields": {"tok_s": 12.5}})
    record = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert record["msg"] == "hello"
    assert record["tok_s"] == 12.5
    assert record["run_id"]
    assert record["git_sha"]