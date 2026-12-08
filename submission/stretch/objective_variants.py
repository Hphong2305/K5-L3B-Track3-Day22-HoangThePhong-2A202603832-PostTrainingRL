"""Bonus S4: Dr. GRPO and GSPO (sequence-level IS) objective variants."""

import math


def _is_finite_num(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_val = sum(values) / n
    return math.sqrt(sum((x - mean_val) ** 2 for x in values) / (n - 1))


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO group-centered advantages without std division.

    Removing std normalization eliminates difficulty bias (where low-variance
    easy/hard groups receive inflated gradient magnitude). Returns
    `(advantages, frac_zero_std)`.
    """
    if not isinstance(rewards, list) or not all(_is_finite_num(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return [], 0.0

    vals = [float(r) for r in rewards]
    advantages: list[float] = []
    zero_std = 0
    num_groups = len(vals) // G
    for idx in range(0, len(vals), G):
        group = vals[idx : idx + G]
        mean_g = sum(group) / G
        if _sample_std(group) <= 1e-8:
            zero_std += 1
        advantages.extend(r - mean_g for r in group)
    return advantages, zero_std / num_groups


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Aggregate masked token losses using a fixed `max_len` constant (Dr. GRPO).

    Dividing by `len(per_token) * max_len` removes length bias compared to
    per-completion length normalization in vanilla GRPO.
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")

    total_loss = 0.0
    for toks, msk in zip(per_token, mask):
        if not isinstance(toks, list) or not isinstance(msk, list) or len(toks) != len(msk):
            raise ValueError("Mỗi hàng trong per_token và mask phải là list cùng độ dài.")
        for tok, m in zip(toks, msk):
            if not _is_finite_num(tok):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                total_loss += float(tok)

    if not per_token:
        return 0.0
    return total_loss / (len(per_token) * max_len)


def gspo_sequence_loss(
    token_log_ratios: list[float],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> tuple[float, float]:
    """Compute sequence-level geometric-mean importance ratio and clipped loss (GSPO).

    `rho_seq = exp(mean(token_log_ratios))` is clipped once at the sequence level
    into `[1 - eps_low, 1 + eps_high]`. Returns `(rho_seq, surrogate_loss)`.
    """
    if not isinstance(token_log_ratios, list) or not token_log_ratios:
        raise ValueError("token_log_ratios phải là list khác rỗng.")
    if not all(_is_finite_num(lr) for lr in token_log_ratios):
        raise ValueError("Mọi phần tử trong token_log_ratios phải là số hữu hạn.")
    if not _is_finite_num(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_num(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is not None and (not _is_finite_num(eps_high) or eps_high < 0.0):
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    mean_log_ratio = sum(float(lr) for lr in token_log_ratios) / len(token_log_ratios)
    rho_seq = math.exp(mean_log_ratio)
    hi = float(eps_low if eps_high is None else eps_high)
    clipped = min(max(rho_seq, 1.0 - float(eps_low)), 1.0 + hi)
    a_val = float(adv)
    loss = -min(rho_seq * a_val, clipped * a_val)
    return rho_seq, (0.0 if loss == 0.0 else float(loss))
