import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as TaskResult

import aiohttp
import tomllib
from aiohttp import web

launch = asyncio.Semaphore(10)
W = Path(os.environ["W"])
ROOT = Path(os.environ.get("SMOL_ROOT", "/shared_nfs/chushi/ps-run/data/smol27-v1")).resolve()
AGENT_TIMEOUT = int(os.environ.get("SMOL_AGENT_TIMEOUT", "4000"))
if AGENT_TIMEOUT <= 0:
    raise ValueError("SMOL_AGENT_TIMEOUT must be positive")
IMG = "savatar101/env-data-agent-train@sha256:7b3f7e22780b431ce0d43717dcef6875cde84baeee824cc87e968374d62d3470"
DOCKER_USER = []
AGENT_USER = []
if os.environ.get("SMOL_RUN_AS_HOST") == "1":
    DOCKER_USER = ["--user", f"{os.getuid()}:{os.getgid()}"]
    AGENT_USER = [
        *DOCKER_USER,
        "--tmpfs",
        f"/workdir:rw,uid={os.getuid()},gid={os.getgid()},mode=0755",
        "-e",
        "HOME=/tmp",
    ]
SAFE = [
    "--network",
    "none",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--pids-limit",
    "160",
    "--cpus",
    "2",
    "--memory",
    "6g",
    "--hostname",
    "smol",
    "-e",
    "OMP_NUM_THREADS=1",
    "-e",
    "OPENBLAS_NUM_THREADS=1",
]


async def dock(*args, data=b"", timeout=180, check=True):
    p = await asyncio.create_subprocess_exec(
        "/usr/bin/docker",
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        b, e = await asyncio.wait_for(p.communicate(data), timeout)
    except BaseException:
        if p.returncode is None:
            p.kill()
            await p.wait()
        raise
    if p.returncode and check:
        raise RuntimeError((args[0], p.returncode, e[-250:]))
    return b


async def grade(task, cfg, answer):
    if not answer.strip():
        return 0.0
    env = []
    for k, v in cfg["verifier"]["env"].items():
        env.extend(["-e", k + "=" + str(v)])
    b = await dock(
        "run",
        "--rm",
        "-i",
        *SAFE,
        *DOCKER_USER,
        *env,
        "-v",
        str(task / "tests") + ":/tests:ro",
        IMG,
        "python3",
        "/tests/grader.py",
        data=answer,
    )
    r = float(b.strip())
    assert r in (0.0, 1.0)
    return r


async def run(*, session, raw_prompt, tools_kwargs, model_name, **kw):
    task = Path(tools_kwargs["task"]["metadata"]["task_path"]).resolve()
    if task.parent not in {ROOT / "raw/train/tasks", ROOT / "raw/eval/tasks"}:
        raise ValueError("Unexpected task root")
    cfg = tomllib.loads((task / "task.toml").read_text())
    inputs = W / "inputs" / cfg["environment"]["env"]["BUCKET_PREFIX"] / "input"
    if not inputs.is_dir() or not inputs.resolve().is_relative_to(W / "inputs"):
        raise ValueError("Invalid input path")
    cid = "s5-" + uuid.uuid4().hex
    path = W / "sock" / cid
    path.mkdir()
    path.chmod(0o755)
    begin = time.monotonic()
    calls = 0
    inference_error = False
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4000)) as client:

        async def forward(req):
            nonlocal inference_error
            try:
                response = await proxy(req)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                inference_error = True
                raise
            if response.status != 200:
                inference_error = True
            return response

        async def proxy(req):
            nonlocal calls
            x = await req.json()
            x["model"] = model_name
            async with client.post(session.base_url.rstrip("/") + "/chat/completions", json=x) as res:
                b = await res.read()
                if res.status == 200:
                    calls += 1
                    if calls == 1 or calls % 10 == 0:
                        print("CALL", time.strftime("%T"), task.name, session.session_id[-6:], calls, flush=True)
                else:
                    print("SM5_HTTP", task.name, res.status, b[:160], flush=True)
                return web.Response(body=b, status=res.status, content_type="application/json")

        app = web.Application(client_max_size=8000000)
        app.router.add_post("/v1/chat/completions", forward)
        srv = web.AppRunner(app, handle_signals=False, shutdown_timeout=2)
        await srv.setup()
        try:
            await web.UnixSite(srv, str(path / "api")).start()
            (path / "api").chmod(0o666)
            async with launch:
                await dock(
                    "run",
                    "--rm",
                    "-d",
                    *SAFE,
                    *AGENT_USER,
                    "--name",
                    cid,
                    "-v",
                    str(inputs) + ":/home/user/input:ro",
                    "-v",
                    str(path) + ":/bridge:ro",
                    "-v",
                    str(W / "tools") + ":/tools:ro",
                    "-v",
                    str(W.parent / "harness/mini") + ":/opt/mini:ro",
                    IMG,
                    "sleep",
                    "4500",
                )
            try:
                data = await dock(
                    "exec",
                    "-i",
                    cid,
                    "python3",
                    "/tools/bridge.py",
                    data=raw_prompt[0]["content"].encode(),
                    timeout=AGENT_TIMEOUT,
                )
            except asyncio.TimeoutError:
                if "SMOL_AGENT_TIMEOUT" not in os.environ:
                    raise
                # Keep completed turns only for an actual agent deadline.
                if not calls or inference_error:
                    raise
                state = await dock("inspect", "--format", "{{.State.Running}} {{.State.OOMKilled}}", cid)
                if state.strip() != b"true false":
                    raise
                print("SM5_TIMEOUT", task.name, calls, session.session_id[-6:], flush=True)
                r = 0.0
            else:
                meta = json.loads(data.decode().strip().splitlines()[-1])
                if meta.get("exit_status") != "Submitted" or not calls:
                    raise RuntimeError((meta.get("exit_status"), str(meta.get("submission"))[:152]))
                answer = await dock("exec", cid, "head", "-c", "65536", "/workdir/answer.txt", check=False)
                r = await grade(task, cfg, answer)
            print(
                "SM5_RESULT",
                task.name,
                session.session_id.split("-rollout-")[-1].split("-")[0],
                calls,
                r,
                round(time.monotonic() - begin, 1),
                session.session_id[-6:],
                flush=True,
            )
            return TaskResult(reward=r, finished=True)
        except Exception as ex:
            print(
                "SM5_ERROR",
                task.name,
                calls,
                type(ex).__name__,
                round(time.monotonic() - begin, 1),
                session.session_id[-6:],
                flush=True,
            )
            raise
        finally:
            await asyncio.gather(srv.cleanup(), dock("rm", "-f", cid, check=False), return_exceptions=True)
            (path / "api").unlink(missing_ok=True)
            path.rmdir()


async def serve(req):
    j = await req.json()
    print("START", time.strftime("%T"), j["session_id"][-6:], flush=True)
    result = await run(
        session=TaskResult(session_id=j["session_id"], base_url=j["base_url"]),
        raw_prompt=[{"content": j["prompt"]}],
        tools_kwargs={"task": {"metadata": {"task_path": j["task_path"]}}},
        model_name=j["model_name"],
    )
    return web.json_response({"reward": result.reward})


os.umask(0o077)
app = web.Application()
app.router.add_post("/episode", serve)
web.run_app(app, path=str(W / "episode.sock"), access_log=None)
