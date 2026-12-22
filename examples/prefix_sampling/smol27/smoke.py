import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pyarrow.parquet as pq
from aiohttp import web
from uni_agent.smolclient import run


async def test(path):
    row = pq.read_table(path).to_pylist()[0]

    i = 0

    async def mock(req):
        nonlocal i
        i += 1
        if i > 2:
            return web.json_response(
                dict(
                    error=dict(
                        message="This model's maximum context length is 100 tokens.",
                        code="context_length_exceeded",
                        type="invalid_request_error",
                    )
                ),
                status=400,
            )
        cmd = [
            "ls /home/user/input; echo notcorrectXYZ > /workdir/answer.txt",
            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        ][i - 1]
        return web.json_response(
            dict(
                id="hello",
                object="chat.completion",
                model="default",
                created=1,
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(
                            role="assistant",
                            content="",
                            tool_calls=[
                                dict(
                                    id="call_" + str(i),
                                    type="function",
                                    function=dict(name="bash", arguments=json.dumps(dict(command=cmd))),
                                )
                            ],
                        ),
                    )
                ],
                usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )
        )

    app = web.Application()
    app.router.add_post("/chat/completions", mock)
    srv = web.AppRunner(app)
    await srv.setup()
    await web.TCPSite(srv, "127.0.0.1", 18184).start()
    result = await run(
        session=NS(base_url="http://127.0.0.1:18184", session_id="test"),
        raw_prompt=row["prompt"],
        tools_kwargs=row["extra_info"]["tools_kwargs"],
        model_name="default",
    )
    assert result.finished and i == 2
    await srv.cleanup()
    print(result)


asyncio.run(test(Path(os.environ["R"]) / "train.parquet"))
if os.getenv("PAIR_ID"):
    asyncio.run(test("/shared_nfs/chushi/ps-run/data/smol27-v1/ready/eval.parquet"))
