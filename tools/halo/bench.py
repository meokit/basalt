"""Probe an already running Flash 1214 server with deterministic short requests."""

import concurrent.futures
import json
import sys
import time
import urllib.request


def request(i):
    if task == "copy":
        prompt = "Copy exactly the following line, no other text:\n" + " ".join(
            ["AZURE"] * 24
        )
    elif task == "code" or task == "mixed" and i % 2:
        prompt = f"In Python implement a thread-safe cache named Cache{i} with comments, tests and type annotations. Output only code."
    else:
        prompt = (
            f"请用中文写一篇关于中国南方农业与降雨的详细文章，第{i+1}版，至少八百字。"
        )
    body = dict(
        model="flash1214",
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        reasoning_effort="none",
        chat_template_kwargs=dict(enable_thinking=False),
        max_tokens=96,
        stream=True,
        stream_options=dict(include_usage=True),
    )
    req = urllib.request.Request(
        "http://127.0.0.1:18091/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    output = ""
    usage = timings = None
    with urllib.request.urlopen(req, timeout=240) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            e = json.loads(line[6:])
            if e.get("error"):
                raise RuntimeError(e["error"])
            usage = e.get("usage") or usage
            timings = e.get("timings") or timings
            for c in e.get("choices", []):
                output += c["delta"].get("content") or ""
    if not output or not usage:
        raise RuntimeError("missing completion")
    return dict(
        content=output,
        usage=usage,
        timings=timings,
        correct=output.strip() == prompt.splitlines()[-1] if task == "copy" else None,
    )


for case in sys.argv[1:]:
    task, n = case.split(":")
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(int(n)) as pool:
        rows = list(pool.map(request, range(int(n))))
    elapsed = time.monotonic() - start
    print(
        json.dumps(
            dict(
                case=case,
                seconds=elapsed,
                throughput=sum(r["usage"]["completion_tokens"] for r in rows) / elapsed,
                rows=rows,
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
