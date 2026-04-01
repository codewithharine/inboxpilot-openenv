from fastapi import FastAPI, Query
from app.env import InboxPilotEnv
from app.models import Action

app = FastAPI(title="InboxPilot OpenEnv")

# default environment
env = InboxPilotEnv(task_name="task_easy")


@app.get("/")
def home():
    return {
        "message": "InboxPilot OpenEnv is running",
        "available_endpoints": ["/reset", "/step", "/state"],
        "available_tasks": ["easy", "medium", "hard"]
    }


@app.post("/reset")
def reset_env(task: str = Query("easy", enum=["easy", "medium", "hard"])):
    global env

    task_map = {
        "easy": "task_easy",
        "medium": "task_medium",
        "hard": "task_hard"
    }

    env = InboxPilotEnv(task_name=task_map[task])
    observation = env.reset()

    return {
        "selected_task": task,
        "observation": observation.model_dump(),
        "message": "Environment reset successfully"
    }


@app.post("/step")
def step_env(action: Action):
    result = env.step(action)
    return result.model_dump()


@app.get("/state")
def get_state():
    return env.state()