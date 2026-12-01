BUDGETS = (1024, 2048, 4096, 8192)


def validate_budget(budget):
    if type(budget) is not int or budget not in BUDGETS:
        raise ValueError("Choose 1024, 2048, 4096 or 8192 reference tokens")
    return budget
