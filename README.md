# InboxPilot OpenEnv

InboxPilot OpenEnv is an OpenEnv-compatible benchmark environment for evaluating agents on realistic email inbox management tasks.

## Problem Statement
Agents must manage an inbox by taking actions such as:
- archiving spam/newsletters
- labeling urgent or meeting emails
- replying to support/customer emails
- escalating security-related issues

The benchmark includes deterministic reward logic and grading.

---

## Features
- FastAPI-based OpenEnv environment
- Multi-step email task simulation
- 3 difficulty levels:
  - Easy
  - Medium
  - Hard
- Deterministic grading (`0.0 → 1.0`)
- Rule-based baseline inference agent
- OpenEnv-compatible API endpoints

---

## Project Structure

```bash
app/
  main.py
  env.py
  models.py
  rewards.py
  graders.py
  tasks.py
data/
  task_easy.json
  task_medium.json
  task_hard.json
inference.py
openenv.yaml
requirements.txt
Dockerfile
README.md

API Endpoints
POST /reset

Resets the environment and loads a selected task.

Example:

/reset?task=easy
POST /step

Takes one action in the environment.

GET /state

Returns current environment state and action history.

How to Run
1. Install dependencies
pip install -r requirements.txt
2. Start the API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
3. Open Swagger Docs
http://localhost:8000/docs
Run Baseline Inference

In another terminal:

python inference.py

Example output:

easy: 1.0
medium: 0.6
hard: 0.12
Grading

Each task is graded deterministically.

Final Score
final_score = correct_actions / total_emails

Range:

1.0 = perfect solution
0.0 = complete failure
Baseline Agent

The included inference.py is a simple rule-based baseline agent that:

archives spam-like emails
labels urgent/meeting/finance emails
escalates security issues
replies to support/general emails

This serves as a reproducible baseline for future model-based improvements.

Future Improvements
Add OpenAI-powered agent
Better task diversity
Stronger hard-task reasoning
Multi-agent or memory-based workflows
Author

Built for hackathon submission.


---

# Step 6.5 — Test Docker (optional but nice)

In terminal, run:

```bash id="ygtv1g"
docker build -t inboxpilot-openenv .