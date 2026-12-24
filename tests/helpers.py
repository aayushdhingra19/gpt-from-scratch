"""A deliberately plain loss calculation, used to check the fast ones."""


def slow_mean_loss(model, tokens, block_size):
    """Score each character after the first, one window and one character at a time."""
    total = 0.0
    for start in range(0, len(tokens) - 1, block_size):
        window = tokens[start : start + block_size + 1]
        log_probs = model(window[None, :-1])[0][0].log_softmax(-1)
        total -= sum(log_probs[t, c].item() for t, c in enumerate(window[1:].tolist()))
    return total / (len(tokens) - 1)
