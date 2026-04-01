import requests
import json
import time

BASE_URL = "http://localhost:8000"


def choose_action(observation):
    """
    Very simple rule-based baseline agent
    """
    email_id = observation.get("current_email_id")
    subject = (observation.get("subject") or "").lower()
    body = (observation.get("body") or "").lower()

    if not email_id:
        return None

    text = subject + " " + body

    # Rule-based decisions
    if "free iphone" in text or "sale" in text or "cashback" in text or "won" in text:
        return {
            "action_type": "archive_email",
            "email_id": email_id,
            "label": None,
            "reply_text": None,
            "to_team": None
        }

    elif "report" in text or "before 4 pm" in text or "asap" in text or "urgent" in text:
        return {
            "action_type": "label_email",
            "email_id": email_id,
            "label": "urgent",
            "reply_text": None,
            "to_team": None
        }

    elif "meeting" in text or "sync" in text or "calendar" in text or "tomorrow" in text:
        return {
            "action_type": "label_email",
            "email_id": email_id,
            "label": "meeting",
            "reply_text": None,
            "to_team": None
        }

    elif "invoice" in text or "finance" in text or "payment overdue" in text or "contract approval" in text:
        return {
            "action_type": "label_email",
            "email_id": email_id,
            "label": "finance",
            "reply_text": None,
            "to_team": None
        }

    elif "phishing" in text or "suspicious login" in text or "security" in text:
        return {
            "action_type": "escalate_email",
            "email_id": email_id,
            "label": None,
            "reply_text": None,
            "to_team": "security"
        }

    else:
        return {
            "action_type": "reply_email",
            "email_id": email_id,
            "label": None,
            "reply_text": "Thank you for your email. We will get back to you shortly.",
            "to_team": None
        }


def run_task(task_name):
    print(f"\n==============================")
    print(f"Running task: {task_name}")
    print(f"==============================")

    try:
        print("Calling /reset...")
        reset_response = requests.post(
            f"{BASE_URL}/reset",
            params={"task": task_name},
            timeout=5
        )
        reset_response.raise_for_status()
        print("Reset response received")

        reset_data = reset_response.json()
        observation = reset_data["observation"]

    except Exception as e:
        print(f"Error during reset for task '{task_name}': {e}")
        return None

    done = False
    final_score = None
    step_num = 0

    while not done:
        step_num += 1
        action = choose_action(observation)

        if action is None:
            print("No action possible. Stopping.")
            break

        print(f"\nStep {step_num} action:")
        print(json.dumps(action, indent=2))

        try:
            print("Calling /step...")
            step_response = requests.post(
                f"{BASE_URL}/step",
                json=action,
                timeout=5
            )
            step_response.raise_for_status()
            print("Step response received")

            step_data = step_response.json()

        except Exception as e:
            print(f"Error during step {step_num} for task '{task_name}': {e}")
            return None

        observation = step_data["observation"]
        reward = step_data["reward"]
        done = step_data["done"]
        info = step_data["info"]

        print(f"Reward: {reward} | Done: {done}")

        if done:
            final_score = info.get("final_score")
            print(f"\nFinal score for {task_name}: {final_score}")
            break

        time.sleep(0.2)

    return final_score


def main():
    print("🚀 Starting baseline inference...")

    results = {}

    for task in ["easy", "medium", "hard"]:
        score = run_task(task)
        results[task] = score

    print("\n==============================")
    print("FINAL RESULTS")
    print("==============================")
    for task, score in results.items():
        print(f"{task}: {score}")


if __name__ == "__main__":
    main()