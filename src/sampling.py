import numpy as np

def random_sampling(pool_ids, n_samples, random_state=42):
    rng = np.random.default_rng(random_state)

    return rng.choice(
        pool_ids,
        size=n_samples,
        replace=False
    )


def least_confidence(probs):
    return 1 - np.max(probs, axis=1)


def margin_sampling(probs):
    sorted_probs = np.sort(probs, axis=1)

    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    return 1 - margin


def entropy_sampling(probs):
    probs = np.clip(probs, 1e-12, 1.0)

    return -np.sum(
        probs * np.log(probs),
        axis=1
    )


def select_samples(
    model,
    X_pool,
    pool_ids,
    n_samples=10,
    strategy="entropy",
    random_state=42
):
    if not 1 <= n_samples <= len(pool_ids):
        raise ValueError("Invalid sample count")

    if len(X_pool) != len(pool_ids):
        raise ValueError("Pool size mismatch")

    if strategy == "random":
        return random_sampling(
            pool_ids,
            n_samples,
            random_state
        )

    probs = model.predict_proba(X_pool)

    strategies = {
        "least_confidence": least_confidence,
        "margin": margin_sampling,
        "entropy": entropy_sampling
    }

    if strategy not in strategies:
        raise ValueError(f"Unknown strategy: {strategy}")

    scores = strategies[strategy](probs)

    selected = np.argsort(
        -scores,
        kind="stable"
    )[:n_samples]

    return pool_ids[selected]