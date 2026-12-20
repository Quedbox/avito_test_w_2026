"""Temporal split guards for 24-hour action labels."""


def validate_days(train_days, evaluation_days):
    if not train_days or not evaluation_days:
        raise ValueError("empty temporal partition")
    if max(train_days) + 2 > min(evaluation_days):
        raise ValueError("at least one full day must separate train and evaluation")


def validate_query_days(frame):
    if frame.groupby("search_id", sort=False).day.nunique(dropna=False).ne(1).any():
        raise ValueError("search_id spans multiple days")
