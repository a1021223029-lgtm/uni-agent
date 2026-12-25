import os

import aiohttp

from uni_agent.tasks import TaskResult


async def run(*, session, raw_prompt, tools_kwargs, model_name, **kw):
    try:
        x = dict(
            session_id=session.session_id,
            base_url=session.base_url,
            prompt=raw_prompt[0]["content"],
            task_path=tools_kwargs["task"]["metadata"]["task_path"],
            model_name=model_name,
        )
        async with aiohttp.ClientSession(
            connector=aiohttp.UnixConnector(path=os.path.join(os.environ["W"], "episode.sock")),
            timeout=aiohttp.ClientTimeout(total=4500),
        ) as c:
            async with c.post("http://localhost/episode", json=x) as r:
                r.raise_for_status()
                return TaskResult(reward=float((await r.json())["reward"]), finished=True)
    except Exception as ex:
        print("SM5_CLIENT_ERROR", repr(ex)[:160], flush=True)
        raise
