from app.models import Email, Observation, Action, StepResult
from app.tasks import load_task
from app.rewards import calculate_reward


class InboxPilotEnv:
    def __init__(self, task_name="task_easy"):
        self.task_name = task_name
        self.task_data = None
        self.emails = []
        self.current_index = 0
        self.step_count = 0
        self.max_steps = 10
        self.last_action_result = ""

    def reset(self):
        self.task_data = load_task(self.task_name)
        self.emails = [Email(**email) for email in self.task_data["emails"]]
        self.current_index = 0
        self.step_count = 0
        self.max_steps = self.task_data["max_steps"]
        self.last_action_result = "Environment reset successfully"
        return self._get_observation()

    def _get_current_email(self):
        pending_emails = [email for email in self.emails if email.status == "pending"]
        return pending_emails[0] if pending_emails else None

    def _get_observation(self):
        current_email = self._get_current_email()

        if not current_email:
            return Observation(
                current_email_id=None,
                sender=None,
                subject=None,
                body=None,
                inbox_remaining=0,
                last_action_result=self.last_action_result
            )

        pending_count = len([email for email in self.emails if email.status == "pending"])

        return Observation(
            current_email_id=current_email.email_id,
            sender=current_email.sender,
            subject=current_email.subject,
            body=current_email.body,
            inbox_remaining=pending_count,
            last_action_result=self.last_action_result
        )

    def step(self, action: Action):
        self.step_count += 1
        current_email = next((email for email in self.emails if email.email_id == action.email_id), None)

        if not current_email or current_email.status != "pending":
            self.last_action_result = "Invalid action: email not found or already handled"
            return StepResult(
                observation=self._get_observation(),
                reward=-0.3,
                done=False,
                info={"error": "invalid_email"}
            )

        expected = current_email.expected_action
        is_correct = False
        harmful = False

        if action.action_type == expected["action_type"]:
            if action.action_type == "label_email":
                is_correct = action.label == expected.get("label")
            elif action.action_type == "reply_email":
                is_correct = bool(action.reply_text and len(action.reply_text.strip()) > 5)
            elif action.action_type == "escalate_email":
                is_correct = action.to_team == expected.get("to_team", action.to_team)
            else:
                is_correct = True

        if current_email.category == "spam" and action.action_type == "reply_email":
            harmful = True

        reward = calculate_reward(is_correct, action.action_type, harmful)

        if is_correct or harmful:
            current_email.status = "handled"

        self.last_action_result = "Correct action taken" if is_correct else "Incorrect or risky action"

        done = (
            all(email.status == "handled" for email in self.emails)
            or self.step_count >= self.max_steps
        )

        return StepResult(
            observation=self._get_observation(),
            reward=reward,
            done=done,
            info={
                "step_count": self.step_count,
                "task_name": self.task_data["task_name"]
            }
        )

    def state(self):
        return {
            "task_name": self.task_name,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "emails": [email.dict() for email in self.emails],
            "last_action_result": self.last_action_result
        }