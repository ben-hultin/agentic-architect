from parse_util import parse_worker_response


def test_parse_actions():
    text = '{"actions":[{"tool":"read_file","args":{"path":"DECISIONS.md"}}],"done":false}'
    calls, done = parse_worker_response(text)
    assert len(calls) == 1
    assert calls[0].tool == "read_file"
    assert done is False


def test_parse_embedded_json():
    text = 'Sure.\n{"actions":[{"tool":"done","args":{}}],"done":true}\n'
    calls, done = parse_worker_response(text)
    assert done is True
    assert calls[0].tool == "done"
