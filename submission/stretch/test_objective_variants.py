"""Unit tests verifying hand-worked examples for Bonus S4 (Dr. GRPO & GSPO)."""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    gspo_sequence_loss,
)


def test_dr_grpo_advantages_hand_worked_and_no_difficulty_bias():
    # Group [1, 0, 0, 1]: mean = 0.5 -> Dr. GRPO gives exact [0.5, -0.5, -0.5, 0.5].
    dr_adv, dr_zero = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_zero == 0.0

    # Small-variance group [1.0, 1.0, 1.0, 0.9] (std = 0.05):
    # Vanilla GRPO inflates the single negative advantage to -0.075 / 0.0501 ≈ -1.497,
    # while Dr. GRPO keeps it proportional to the raw reward gap (-0.075).
    grpo_adv, _ = group_advantages([1.0, 1.0, 1.0, 0.9], G=4)
    dr_small, _ = dr_grpo_advantages([1.0, 1.0, 1.0, 0.9], G=4)
    assert grpo_adv[-1] == pytest.approx(-0.075 / (0.05 + 1e-4), rel=1e-6)
    assert dr_small == pytest.approx([0.025, 0.025, 0.025, -0.075])

    # Degenerate zero-std group
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 1.0], G=4) == ([0.0] * 4, 1.0)


def test_dr_grpo_vs_grpo_and_dapo_aggregation_hand_worked():
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    # GRPO: ((-1)/1 + (1+1+1)/3) / 2 = 0.0
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    # DAPO: (-1 + 1 + 1 + 1) / 4 = 0.5
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    # Dr. GRPO (max_len=4): (-1 + 1 + 1 + 1) / (2 * 4) = 0.25
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_gspo_sequence_level_is_hand_worked():
    # Ratios r1=2.0, r2=0.5 with adv=+1.0, eps=0.2:
    # Token-level GRPO: mean(clipped_token_loss(2.0, 1), clipped_token_loss(0.5, 1)) = (-1.2 - 0.5)/2 = -0.85
    token_mean = (clipped_token_loss(2.0, 1.0) + clipped_token_loss(0.5, 1.0)) / 2.0
    assert token_mean == pytest.approx(-0.85)
    # Sequence-level GSPO: rho_seq = sqrt(2.0 * 0.5) = 1.0 -> loss = -1.0 (not clipped)
    rho, loss = gspo_sequence_loss([math.log(2.0), math.log(0.5)], adv=1.0, eps_low=0.2)
    assert rho == pytest.approx(1.0)
    assert loss == pytest.approx(-1.0)

    # Ratios r1=1.69, r2=1.0 -> rho_seq = 1.3:
    # Symmetric eps_high=0.2 clips to 1.2 (-1.2); Clip-Higher eps_high=0.28 clips to 1.28 (-1.28).
    rho_sym, loss_sym = gspo_sequence_loss([math.log(1.69), 0.0], adv=1.0, eps_low=0.2, eps_high=0.2)
    rho_hi, loss_hi = gspo_sequence_loss([math.log(1.69), 0.0], adv=1.0, eps_low=0.2, eps_high=0.28)
    assert rho_sym == pytest.approx(1.3) and loss_sym == pytest.approx(-1.2)
    assert rho_hi == pytest.approx(1.3) and loss_hi == pytest.approx(-1.28)

    # Negative advantage clipping: rho_seq = 0.75, adv = -1.0 -> clipped to 0.8 -> loss = 0.8
    rho_neg, loss_neg = gspo_sequence_loss([math.log(0.75)], adv=-1.0, eps_low=0.2)
    assert rho_neg == pytest.approx(0.75) and loss_neg == pytest.approx(0.8)


def test_variant_input_validation():
    with pytest.raises(ValueError):
        dr_grpo_advantages([True, False], G=2)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[True]], max_len=4)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        gspo_sequence_loss([], adv=1.0)
    with pytest.raises(ValueError):
        gspo_sequence_loss([float("nan")], adv=1.0)
