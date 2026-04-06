import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from env import EmailTriageEnv
import uvicorn

app = FastAPI()
envs = {}

@app.post("/reset")
async def reset(body: dict = {}):
    task = body.get("task", "easy")
    env = EmailTriageEnv(task_name=task)
    envs["current"] = env
    result = await env.reset()
    return result

@app.post("/step")
async def step(body: dict = {}):
    env = envs.get("current")
    if not env:
        return {"error": "Call /reset first"}
    action = body.get("action", {})
    result = await env.step(action)
    return result

@app.get("/state")
async def state():
    env = envs.get("current")
    if not env:
        return {"error": "Call /reset first"}
    return await env.state()

def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()