def calculate_reward(is_correct: bool, action_type: str, harmful: bool = False):
    if harmful:
        return -0.5

    if is_correct:
        if action_type == "label_email":
            return 0.3
        elif action_type == "reply_email":
            return 0.4
        elif action_type == "archive_email":
            return 0.2
        elif action_type == "escalate_email":
            return 0.5

    return -0.2