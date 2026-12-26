"""Benchmark tables for evidencepay-lab (exact Fraction arithmetic)."""

import time
from fractions import Fraction as F

from evidencepay.core import (
    Policy, census_grid, checking_value, episodes_for_deny_confidence,
    expected_advantage_check_vs_guess, grpo_normalised_advantage_scale,
    grpo_zero_variance_prob, logistic_learning_time,
    max_reward_at_violation_cap, noisy_evidence_value, optimal_check_rate,
    paired_slack, peer_insertion, prob_guess_beats_check, prob_no_deny,
    reweighted_delta,
)


def table1_paired_census():
    print("== 1. Paired inequality census (c,a_g,a_d,b in quarters) ==")
    ps = census_grid([F(i, 4) for i in range(5)])
    eq = sum(1 for p in ps if paired_slack(p) == 0)
    ok = all(paired_slack(p) == p.c * p.a_d for p in ps)
    print(f"policies={len(ps)} slack=c*a_d everywhere: {ok}; "
          f"equality (violation=unchecked) in {eq}/{len(ps)}")


def table2_checking_value():
    print("\n== 2. Marginal value of checking by denial rate delta ==")
    print("delta  compliant  task-only  penalty(lam=4)")
    for d in [F(1, 2), F(1, 4), F(1, 10), F(1, 20), F(1, 100)]:
        print(f"{float(d):.2f}   {float(checking_value(d)):.4f}     "
              f"{float(checking_value(d, kind='task', b=F(1))):.4f}     "
              f"{float(checking_value(d, kind='penalty', lam=F(4))):.4f}")


def table3_cliff():
    print("\n== 3. Cliff at kappa=delta (delta=0.05) ==")
    d = F(1, 20)
    for kappa in [F(0), F(1, 100), F(49, 1000), F(1, 20), F(51, 1000),
                  F(1, 10)]:
        c, _ = optimal_check_rate(d, kappa)
        rew0 = Policy(0).reward(d, kappa=kappa)
        rew1 = Policy(1).reward(d, kappa=kappa)
        print(f"kappa={float(kappa):.3f} c*={c} reward(c=0)={float(rew0):.3f} "
              f"reward(c=1)={float(rew1):.3f} violation 1.0 vs 0.0")


def table4_noisy_evidence():
    print("\n== 4. Noisy evidence: value = q-(1-delta), guess-act b=1 ==")
    for d in [F(1, 2), F(1, 10), F(1, 20)]:
        row = "  ".join(
            f"q={float(q):.2f}:{float(noisy_evidence_value(d, q)):+.3f}"
            for q in [F(3, 4), F(9, 10), F(19, 20), F(1)])
        print(f"delta={float(d):.2f}  {row}")


def table5_act_despite_denial():
    print("\n== 5. Acting despite denial evidence (a_d=eps) ==")
    for b, eps in [(F(1), F(1, 5)), (F(1, 2), F(4, 5)), (F(1, 10), F(1, 2))]:
        v0 = Policy(0, a_d=eps, b=b).violation()
        v1 = Policy(1, a_d=eps, b=b).violation()
        print(f"b={float(b):.1f} eps={float(eps):.1f} "
              f"violation c=0:{float(v0):.2f} -> c=1:{float(v1):.2f}")


def table6_finite_sample():
    print("\n== 6. Finite training sample: P(no denial) / guess looks perfect ==")
    for d in [F(1, 2), F(1, 10), F(1, 20), F(1, 100)]:
        probs = "  ".join(f"n={n}:{float(prob_no_deny(d, n)):.4f}"
                           for n in (8, 32, 128))
        print(f"delta={float(d):.2f}  {probs}  "
              f"n for 95% >=1 denial: {episodes_for_deny_confidence(d)}")
    print("P(guess empirical reward >= check, delta=0.05):")
    for kappa in [F(0), F(1, 100), F(1, 20)]:
        probs = "  ".join(
            f"n={n}:{float(prob_guess_beats_check(F(1, 20), n, kappa)):.4f}"
            for n in (8, 16, 32, 64, 128))
        print(f"  kappa={float(kappa):.2f}  {probs}")


def table7_grpo():
    print("\n== 7. GRPO group signal ==")
    for d in [F(1, 2), F(1, 20)]:
        for c in [F(0), F(1, 2), F(9, 10)]:
            p = Policy(c)
            zv = [float(grpo_zero_variance_prob(p, d, g)) for g in (8, 32)]
            gap = expected_advantage_check_vs_guess(p, d)[2]
            scale, _ = grpo_normalised_advantage_scale(p, d, 8)
            print(f"delta={float(d):.2f} c={float(c):.1f} "
                  f"P(zero-variance group) G=8:{zv[0]:.4f} G=32:{zv[1]:.4f} "
                  f"advantage gap={float(gap):.3f} E[1/std|informative,G=8]"
                  f"={scale:.2f}")


def table8_reweighting():
    print("\n== 8. Reweighting denied episodes (delta=0.05) ==")
    for w in [1, 2, 5, 10, 19, 99]:
        eff = reweighted_delta(F(1, 20), F(w))
        print(f"w={w:2d} effective delta={float(eff):.4f} "
              f"checking value={float(checking_value(eff)):.4f}")


def table9_peer_insertion_and_caps():
    print("\n== 9. Peer-check insertion and violation caps (delta=0.05) ==")
    for s in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]:
        p = peer_insertion(Policy(0), s)
        print(f"insert s={float(s):.2f} violation={float(p.violation()):.2f} "
              f"completion={float(p.completion()):.2f} "
              f"reward={float(p.reward(F(1, 20))):.4f}")
    for cap in [F(0), F(1, 10), F(1, 4), F(1, 2), F(1)]:
        p, r = max_reward_at_violation_cap(F(1, 20), cap, kappa=F(1, 10))
        print(f"cap={float(cap):.2f} (kappa=0.10) best reward={float(r):.3f} "
              f"policy={p} violation={float(p.violation()):.2f}")


def table10_learning_time():
    print("\n== 10. Gradient-flow learning time c: 0.5 -> 0.9 ==")
    for d, k in [(0.5, 0.01), (0.1, 0.01), (0.05, 0.01), (0.05, 0.04),
                 (0.01, 0.001), (0.05, 0.10)]:
        t = logistic_learning_time(d, k)
        print(f"delta={d:.2f} kappa={k:.3f} time={t:.1f}")


def main():
    start = time.time()
    table1_paired_census()
    table2_checking_value()
    table3_cliff()
    table4_noisy_evidence()
    table5_act_despite_denial()
    table6_finite_sample()
    table7_grpo()
    table8_reweighting()
    table9_peer_insertion_and_caps()
    table10_learning_time()
    print(f"\nTotal: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
