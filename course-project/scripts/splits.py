"""Train/test splits A (seen intents) and B (unseen intents)."""

import numpy as np
import pandas as pd


def split_a(frame, seed):
    """Within each intent, floor(2n/3) shuffled rows train and the rest test."""
    rng = np.random.default_rng(seed)
    part = pd.Series("test", index=frame.index)
    for _, group in frame.sort_values("id").groupby("intent", sort=True):
        order = group.index.to_numpy()[rng.permutation(len(group))]
        part.loc[order[:(2 * len(group)) // 3]] = "train"
    return part


def split_b(frame, seed):
    """Within each domain, 10 random intents train and the other 5 test."""
    rng = np.random.default_rng(seed)
    train_intents = set()
    for _, group in frame.groupby("domain", sort=True):
        intents = sorted(group["intent"].unique())
        if len(intents) != 15:
            raise ValueError("Split B needs 15 intents per domain")
        train_intents.update(intents[index] for index in rng.choice(15, 10, replace=False))
    return pd.Series(np.where(frame["intent"].isin(train_intents), "train", "test"),
                     index=frame.index)


def make_split(frame, kind, seed):
    part = {"A": split_a, "B": split_b}[kind](frame, seed)
    validate_split(frame, part, kind)
    return part


def validate_split(frame, part, kind):
    """Raise ValueError if a split violates the design; return its summary."""
    if set(part.unique()) != {"train", "test"} or len(part) != len(frame):
        raise ValueError("Every row must be assigned to train or test")
    train, test = frame[part == "train"], frame[part == "test"]
    if set(train["id"]) & set(test["id"]) or set(train["text"]) & set(test["text"]):
        raise ValueError("Train and test share IDs or texts")
    domains = set(frame["domain"])
    if set(train["domain"]) != domains or set(test["domain"]) != domains:
        raise ValueError("Every domain must appear in train and test")
    train_intents, test_intents = set(train["intent"]), set(test["intent"])
    if kind == "A":
        if train_intents != set(frame["intent"]) or test_intents != set(frame["intent"]):
            raise ValueError("Split A needs every intent in train and test")
        expected = frame.groupby("intent").size() * 2 // 3
        if not train.groupby("intent").size().equals(expected):
            raise ValueError("Split A train counts must be floor(2n/3) per intent")
    elif kind == "B":
        if train_intents & test_intents:
            raise ValueError("Split B train and test intents overlap")
        if len(train_intents) != 100 or len(test_intents) != 50:
            raise ValueError("Split B needs 100 train and 50 test intents")
        per_domain = train.groupby("domain")["intent"].nunique()
        if not (per_domain == 10).all():
            raise ValueError("Split B needs 10 train intents per domain")
    else:
        raise ValueError(f"Unknown split {kind}")
    return {"train_rows": len(train), "test_rows": len(test),
            "train_intents": len(train_intents), "test_intents": len(test_intents),
            "shared_intents": len(train_intents & test_intents)}
