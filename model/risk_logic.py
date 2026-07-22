def assign_risk(prob):
    if prob < 0.30:
        return "LOW"
    elif prob < 0.75:
        return "MEDIUM"
    else:
        return "HIGH"