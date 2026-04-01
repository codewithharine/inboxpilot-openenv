def grade_task(emails, action_history):
    """
    Deterministic grader:
    Score = (# correct actions) / (# total emails)
    """

    if not emails:
        return 0.0

    total_emails = len(emails)

    correct_count = sum(
        1 for action in action_history if action.get("is_correct") is True
    )

    final_score = correct_count / total_emails
    return round(max(0.0, min(1.0, final_score)), 2)