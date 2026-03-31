from app.env import InboxPilotEnv
from app.models import Action


def run_demo():
    env = InboxPilotEnv(task_name="task_easy")

    print("\n--- RESETTING ENVIRONMENT ---")
    obs = env.reset()
    print(obs.model_dump())

    print("\n--- TAKING ACTION 1 ---")
    action1 = Action(
        action_type="archive_email",
        email_id="mail_001"
    )
    result1 = env.step(action1)
    print(result1.model_dump())

    print("\n--- TAKING ACTION 2 ---")
    action2 = Action(
        action_type="label_email",
        email_id="mail_002",
        label="urgent"
    )
    result2 = env.step(action2)
    print(result2.model_dump())

    print("\n--- CURRENT STATE ---")
    print(env.state())


if __name__ == "__main__":
    run_demo()