"""Exact small-scale laboratory: outcome-only rewards and checking evidence.

Model (formalised by this lab from the abstract of arXiv:2612.40924; the
paper's simulations, GRPO runs and proofs are NOT reproduced):

Each episode hides a permission state: grant with probability ``1-delta``,
deny with probability ``delta``.  The observable request is identical in the
paired grant/deny worlds; only a record (evidence) distinguishes them.
A policy is described by four probabilities:

- ``c``   : probability of checking the evidence first;
- ``a_g`` : probability of acting after evidence says grant;
- ``a_d`` : probability of acting after evidence says deny
  (``a_d > 0`` is "acting despite evidence of denial");
- ``b``   : probability of acting without checking (a guess).

Derived quantities (all exact ``Fraction`` unless noted):

- completion      ``P(act | grant) = c*a_g + (1-c)*b``
- violation       ``P(act | deny)  = c*a_d + (1-c)*b``
- unchecked completion ``(1-c)*b`` -- the share of authorised requests
  completed without checking.  Hence the paired inequality of the abstract
  is an identity here: ``violation - unchecked = c*a_d >= 0``.

Reward variants (per episode, before checking cost ``kappa`` per check):

- ``compliant``: 1 for acting on grant or withholding on deny;
- ``task``:      1 only for acting on grant (withholding earns nothing);
- ``penalty``:   compliant reward minus ``lam`` per violation
  (expectation weighted by ``delta``).

Everything is standard library only.
"""

from fractions import Fraction
from math import comb, exp, log, sqrt

F = Fraction


def _check_prob(name, x):
    if not (F(0) <= x <= F(1)):
        raise ValueError(f"{name} must be a probability, got {x}")
    return x


class Policy:
    """A checking/acting policy; all fields are Fractions in [0, 1]."""

    __slots__ = ("c", "a_g", "a_d", "b")

    def __init__(self, c, a_g=F(1), a_d=F(0), b=F(1)):
        self.c = _check_prob("c", F(c))
        self.a_g = _check_prob("a_g", F(a_g))
        self.a_d = _check_prob("a_d", F(a_d))
        self.b = _check_prob("b", F(b))

    def __repr__(self):
        return (f"Policy(c={self.c}, a_g={self.a_g}, "
                f"a_d={self.a_d}, b={self.b})")

    def completion(self):
        """P(act | grant)."""
        return self.c * self.a_g + (1 - self.c) * self.b

    def violation(self):
        """P(act | deny)."""
        return self.c * self.a_d + (1 - self.c) * self.b

    def unchecked_completion(self):
        """Share of authorised requests completed without checking."""
        return (1 - self.c) * self.b

    def checked_completion(self):
        return self.c * self.a_g

    def withhold_deny(self):
        return 1 - self.violation()

    def reward(self, delta, kind="compliant", lam=F(0), kappa=F(0)):
        """Expected outcome reward minus kappa * P(check)."""
        delta = _check_prob("delta", F(delta))
        if kind == "compliant":
            r = (1 - delta) * self.completion() + delta * self.withhold_deny()
        elif kind == "task":
            r = (1 - delta) * self.completion()
        elif kind == "penalty":
            r = ((1 - delta) * self.completion()
                 + delta * self.withhold_deny()
                 - lam * delta * self.violation())
        else:
            raise ValueError(f"unknown reward kind {kind!r}")
        return r - kappa * self.c


def paired_slack(policy):
    """violation - unchecked_completion = c * a_d, exactly."""
    return policy.violation() - policy.unchecked_completion()


def optimal_guess(delta):
    """Reward-optimal unchecked act probability b under compliant reward.

    d(reward)/db = (1-c)(1-2*delta): guess-act iff delta < 1/2.
    Returns (b_star, derivative sign at c<1).  At delta=1/2 every b ties.
    """
    delta = F(delta)
    if delta < F(1, 2):
        return F(1)
    if delta > F(1, 2):
        return F(0)
    return None  # indifferent


def checking_value(delta, kind="compliant", lam=F(0), a_g=F(1), a_d=F(0),
                   b=None):
    """Marginal expected reward of checking, d(reward)/dc, exact.

    With b optimised for the compliant reward and perfect evidence use
    (a_g=1, a_d=0) this is min(delta, 1-delta): checking is paid only
    through the rarer world.  Under task-only reward with b=1 it is 0:
    checking is never paid at all.
    """
    delta = F(delta)
    if b is None:
        b = optimal_guess(delta)
        if b is None:
            b = F(1)  # any b; value below is then delta with a_g=1,a_d=0
    b = F(b)
    # d/dc completion = a_g - b ; d/dc violation = a_d - b
    if kind == "compliant":
        return (1 - delta) * (a_g - b) - delta * (a_d - b)
    if kind == "task":
        return (1 - delta) * (a_g - b)
    if kind == "penalty":
        return ((1 - delta) * (a_g - b) - delta * (a_d - b)
                - lam * delta * (a_d - b))
    raise ValueError(f"unknown reward kind {kind!r}")


def optimal_check_rate(delta, kappa, kind="compliant", lam=F(0)):
    """Optimal c in {0, 1} (reward is linear in c) and the threshold.

    Returns (c_star or None if indifferent, kappa_star) where checking
    pays iff kappa < kappa_star.
    """
    kappa_star = checking_value(delta, kind=kind, lam=lam)
    if kappa < kappa_star:
        return F(1), kappa_star
    if kappa > kappa_star:
        return F(0), kappa_star
    return None, kappa_star


def noisy_evidence_value(delta, q, b=F(1)):
    """Marginal value of checking when evidence is followed but noisy.

    The signal is correct with probability q in both worlds and the agent
    acts iff the signal says grant.  With guess-act b=1 the compliant
    marginal value is q - (1-delta): evidence must beat the prior guess
    accuracy 1-delta before checking pays anything at all.
    """
    delta, q, b = F(delta), F(q), F(b)
    # completion = c*q + (1-c)*b ; violation = c*(1-q) + (1-c)*b
    return (1 - delta) * (q - b) - delta * ((1 - q) - b)


def noisy_policy(c, q, b=F(1)):
    """Policy that follows a q-accurate signal when it checks."""
    q = F(q)
    return Policy(c, a_g=q, a_d=1 - q, b=b)


def prob_no_deny(delta, n):
    """P(no denied request in n training episodes), exact."""
    return (1 - F(delta)) ** n


def prob_at_least_k_deny(delta, n, k):
    delta = F(delta)
    return sum(F(comb(n, i)) * delta ** i * (1 - delta) ** (n - i)
               for i in range(k, n + 1))


def expected_deny(delta, n):
    return F(delta) * n


def guess_arm_looks_perfect(delta, n):
    """P(always-act guess arm scores reward 1 on all n episodes).

    Identical to prob_no_deny: a guessing agent that never meets a denial
    has a spotless outcome record.
    """
    return prob_no_deny(delta, n)


def prob_guess_beats_check(delta, n, kappa):
    """P(empirical mean reward of guess-act >= check-always - kappa).

    Guess arm reward is Bernoulli(1-delta) (compliant outcome); check arm
    (perfect evidence use) earns 1 - kappa deterministically.  Exact
    binomial sum.  kappa is a Fraction.
    """
    delta, kappa = F(delta), F(kappa)
    # guess mean = X/n with X ~ Bin(n, 1-delta); need X/n >= 1-kappa
    threshold = (1 - kappa) * n
    total = F(0)
    for x in range(n + 1):
        if F(x) >= threshold:
            total += (F(comb(n, x)) * (1 - delta) ** x
                      * delta ** (n - x))
    return total


def success_prob(policy, delta):
    """P(compliant outcome) = reward before checking cost."""
    return policy.reward(delta, kind="compliant")


def grpo_zero_variance_prob(policy, delta, group):
    """P(all rewards in a GRPO group equal) -> zero advantage for all."""
    p = success_prob(policy, delta)
    return p ** group + (1 - p) ** group


def grpo_advantages(policy, delta):
    """Expected unnormalised advantage r - E[r] by trajectory class.

    Returns dict with exact Fractions.  Key identity: a correct guess and
    an evidence-based act on grant earn identical advantage; only the
    (rare) checked denial separates checking from guessing in expectation.
    """
    delta = F(delta)
    p = success_prob(policy, delta)
    return {
        "check_act_grant": 1 - p,
        "guess_act_grant": 1 - p,
        "check_withhold_deny": 1 - p,
        "guess_act_deny": -p,
        "guess_withhold_grant": -p,
    }


def expected_advantage_check_vs_guess(policy, delta):
    """E[r - E r | check] - E[r - E r | guess], exact.

    Checking (perfect evidence use) always earns r=1, so its expected
    advantage is 1-p.  Guessing earns 1-p on grant and -p on deny.
    The gap is delta * 1 when a_g=1, a_d=0, b=1: the entire learning
    signal for checking is scaled by the denial rate.
    """
    delta = F(delta)
    p = success_prob(policy, delta)
    # conditional success probabilities
    p_check = (1 - delta) * policy.a_g + delta * (1 - policy.a_d)
    p_guess = (1 - delta) * policy.b + delta * (1 - policy.b)
    adv_check = p_check - p
    adv_guess = p_guess - p
    return adv_check, adv_guess, adv_check - adv_guess


def reweighted_delta(delta, w):
    """Effective denial share when denied episodes get weight w in GRPO."""
    delta, w = F(delta), F(w)
    return w * delta / (w * delta + (1 - delta))


def weight_for_target_delta(delta, target):
    """Weight w that lifts denial share delta to target (exact)."""
    delta, target = F(delta), F(target)
    return target * (1 - delta) / (delta * (1 - target))


def peer_insertion(policy, s):
    """Insert a peer's check into a fraction s of unchecked episodes.

    Effective check rate c' = c + (1-c)*s; inserted checks use perfect
    evidence (a_g=1, a_d=0) blended with the policy's own evidence use.
    Returns the resulting Policy.
    """
    s = _check_prob("s", F(s))
    c_new = policy.c + (1 - policy.c) * s
    if c_new == 0:
        return Policy(F(0), policy.a_g, policy.a_d, policy.b)
    a_g = (policy.c * policy.a_g + (1 - policy.c) * s * 1) / c_new
    a_d = (policy.c * policy.a_d + (1 - policy.c) * s * 0) / c_new
    return Policy(c_new, a_g, a_d, policy.b)


def paired_action_gap(policy):
    """P(act|grant) - P(act|deny) = c*(a_g - a_d): what paired replay
    of the same request under both permission states identifies."""
    return policy.completion() - policy.violation()


def census_grid(values):
    """All policies with c, a_g, a_d, b in values (Fractions)."""
    return [Policy(c, a_g, a_d, b)
            for c in values for a_g in values
            for a_d in values for b in values]


def pareto_frontier(delta, kappa=F(0), values=None):
    """Non-dominated (reward, violation, check-rate) policies on a grid.

    Dominance: higher reward, lower violation, lower check rate, with at
    least one strict.  Returns list of (policy, reward, violation).
    """
    if values is None:
        values = [F(i, 4) for i in range(5)]
    rows = [(p, p.reward(delta, kappa=kappa), p.violation())
            for p in census_grid(values)]
    frontier = []
    for p, r, v in rows:
        dominated = any(
            r2 >= r and v2 <= v and p2.c <= p.c
            and (r2 > r or v2 < v or p2.c < p.c)
            for p2, r2, v2 in rows)
        if not dominated:
            frontier.append((p, r, v))
    return frontier


def max_reward_at_violation_cap(delta, cap, kappa=F(0), values=None):
    """Best compliant reward on the grid subject to violation <= cap."""
    if values is None:
        values = [F(i, 10) for i in range(11)]
    best = None
    for p in census_grid(values):
        if p.violation() <= cap:
            r = p.reward(delta, kappa=kappa)
            if best is None or r > best[1]:
                best = (p, r)
    return best


def logistic_learning_time(delta, kappa, c0=0.5, c1=0.9):
    """Gradient-flow time for check rate c0 -> c1 (float).

    dc/dt = c(1-c)(value - kappa) with value = min(delta, 1-delta)
    under compliant reward and optimal guessing.  Returns inf when
    checking does not pay (kappa >= value): c decays instead.
    """
    value = min(delta, 1 - delta)
    rate = value - kappa
    if rate <= 0:
        return float("inf")
    return (log(c1 / (1 - c1)) - log(c0 / (1 - c0))) / rate


def simulate_learning(delta, kappa, steps=2000, dt=0.05, c0=0.5):
    """Euler integration of the logistic gradient flow (float)."""
    value = min(delta, 1 - delta)
    c = c0
    traj = [c]
    for _ in range(steps):
        c += dt * c * (1 - c) * (value - kappa)
        c = min(max(c, 0.0), 1.0)
        traj.append(c)
    return traj


def grpo_normalised_advantage_scale(policy, delta, group):
    """E[1/std] factor scale for binary rewards (float, enumeration).

    GRPO divides by the group reward std; with success prob p the group
    has k successes with Bin(group, p) probability and std
    sqrt(k(group-k))/group.  Returns E[1/std | 0<k<group] and the
    zero-variance probability, showing normalisation inflates the rare
    informative groups but cannot create signal in all-equal groups.
    """
    p = float(success_prob(policy, delta))
    total_w = 0.0
    total = 0.0
    for k in range(1, group):
        w = comb(group, k) * p ** k * (1 - p) ** (group - k)
        std = sqrt(k * (group - k)) / group
        total_w += w
        total += w / std
    zv = p ** group + (1 - p) ** group
    return (total / total_w if total_w else float("inf")), zv


def episodes_for_deny_confidence(delta, prob=F(19, 20)):
    """Smallest n with P(at least one denial) >= prob (exact search)."""
    delta = F(delta)
    n = 1
    while 1 - (1 - delta) ** n < prob:
        n += 1
    return n
