"""Small, explicit PPO implementation. Pure Python; tabular actor and critic.

The policy gradient is analytic. This is PPO, but deliberately does not use
neural networks, token generation, or any pretrained language model.
"""
import math
import random


def softmax(logits):
    maximum = max(logits)
    weights = [math.exp(x - maximum) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


def logprob(logits, action):
    maximum = max(logits)
    return logits[action] - maximum - math.log(sum(math.exp(x - maximum) for x in logits))


def categorical(probs, rng):
    u, cumulative = rng.random(), 0.0
    for i, prob in enumerate(probs):
        cumulative += prob
        if u < cumulative:
            return i
    return len(probs) - 1


def kl_divergence(probs, reference):
    return sum(p * math.log(p / q) for p, q in zip(probs, reference) if p > 0)


def clip_objective(ratio, advantage, epsilon=0.2):
    clipped = max(1 - epsilon, min(1 + epsilon, ratio))
    return min(ratio * advantage, clipped * advantage)


def gae(rewards, values, next_values, terminated, episode_ends, gamma=0.99, lam=0.95):
    """True terminal: no bootstrap. Timeout: bootstrap, but no cross-reset trace."""
    advantages = [0.0] * len(rewards)
    carry = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (not terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (not episode_ends[t]) * carry
        advantages[t] = carry
    return advantages, [a + v for a, v in zip(advantages, values)]


class Adam:
    def __init__(self, size, lr):
        self.lr, self.t = lr, 0
        self.m, self.v = [0.0] * size, [0.0] * size

    def step(self, parameters, gradients):
        """Gradient ascent. Callers supply negative loss gradients."""
        self.t += 1
        for i, g in enumerate(gradients):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m = self.m[i] / (1 - 0.9 ** self.t)
            v = self.v[i] / (1 - 0.999 ** self.t)
            parameters[i] += self.lr * m / (math.sqrt(v) + 1e-8)
            parameters[i] = max(-20.0, min(20.0, parameters[i]))


class TabularPPO:
    def __init__(self, states, actions, seed=0, actor_lr=0.04, critic_lr=0.08):
        self.states, self.actions = states, actions
        self.logits = [0.0] * (states * actions)
        self.values = [0.0] * states
        self.actor_optim = Adam(states * actions, actor_lr)
        self.critic_optim = Adam(states, critic_lr)
        self.rng = random.Random(seed)

    def probs(self, state):
        start = state * self.actions
        return softmax(self.logits[start:start + self.actions])

    def sample(self, state):
        probs = self.probs(state)
        action = categorical(probs, self.rng)
        return action, math.log(probs[action])

    def update(self, batch, epochs=4, minibatch=32, epsilon=0.2,
               entropy_coef=0.01, reference=None, beta=0.0):
        """Clipped surrogate plus entropy minus exact categorical KL penalty.

        Old log probabilities remain frozen for all epochs of this batch.
        Reference is independently frozen across the whole RLHF experiment.
        """
        n = len(batch['states'])
        adv = batch['advantages'][:]
        mean = sum(adv) / n
        std = math.sqrt(sum((a - mean) ** 2 for a in adv) / n + 1e-8)
        adv = [(a - mean) / std for a in adv]
        # Keep beta in raw reward units when advantages are normalized.
        effective_beta = beta / std
        indices = list(range(n))
        clip_count, count, kl_total = 0, 0, 0.0
        for _ in range(epochs):
            self.rng.shuffle(indices)
            for begin in range(0, n, minibatch):
                ids = indices[begin:begin + minibatch]
                ag, vg = [0.0] * len(self.logits), [0.0] * self.states
                for i in ids:
                    s, action = batch['states'][i], batch['actions'][i]
                    probs = self.probs(s)
                    ratio = math.exp(math.log(probs[action]) - batch['old_logprobs'][i])
                    clipped = (adv[i] >= 0 and ratio > 1 + epsilon) or (adv[i] < 0 and ratio < 1 - epsilon)
                    coefficient = 0.0 if clipped else ratio * adv[i]
                    entropy = -sum(p * math.log(p) for p in probs)
                    kl = kl_divergence(probs, reference[s]) if reference else 0.0
                    for a, prob in enumerate(probs):
                        grad = coefficient * ((a == action) - prob)
                        grad -= entropy_coef * prob * (math.log(prob) + entropy)
                        if reference:
                            grad -= effective_beta * prob * (math.log(prob / reference[s][a]) - kl)
                        ag[s * self.actions + a] += grad / len(ids)
                    vg[s] += (batch['returns'][i] - self.values[s]) / len(ids)
                    clip_count += clipped
                    count += 1
                    kl_total += kl
                self.actor_optim.step(self.logits, ag)
                self.critic_optim.step(self.values, vg)
        return {'clip_fraction': clip_count / count, 'mean_update_kl': kl_total / count}
