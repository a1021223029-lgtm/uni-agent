import asyncio
import json
import os
import sys


async def relay(r, w):
    try:
        while b := await r.read(65536):
            w.write(b)
            await w.drain()
    finally:
        w.close()


async def connect(r, w):
    rr, ww = await asyncio.open_unix_connection("/bridge/api")
    await asyncio.gather(relay(r, ww), relay(rr, w), return_exceptions=True)


async def main():
    server = await asyncio.start_server(connect, "127.0.0.1", 19000)
    prompt = sys.stdin.read()
    env = dict(
        os.environ,
        LD_LIBRARY_PATH="/opt/mini/lib",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        MSWEA_SILENT_STARTUP="1",
        LITELLM_TELEMETRY="False",
        NO_PROXY="*",
    )
    agent = dict(
        step_limit=0,
        cost_limit=0,
        system_template=(
            "You are a data analysis agent. Use the bash tool to inspect the supplied data and solve the task."
        ),
        instance_template=(
            "{{task}}\n\nUse bash tool calls to run commands, including Python as needed. "
            "Each command runs in a new shell. Once you have written /workdir/answer.txt, "
            "submit with a separate bash command: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        ),
    )
    data = json.dumps(dict(task=prompt, gateway_url="http://127.0.0.1:19000/v1", agent=agent)).encode()
    p = await asyncio.create_subprocess_exec(
        "/opt/mini/bin/python", "/tools/run_agent.py", env=env, stdin=asyncio.subprocess.PIPE
    )
    await p.communicate(data)
    server.close()
    await server.wait_closed()
    sys.exit(p.returncode)


asyncio.run(main())
