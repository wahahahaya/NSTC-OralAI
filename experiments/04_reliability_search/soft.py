"""Reachability labels weighted by reliability, and walks whose reward is multiplied by path reliability.
All arms use this code; rho = 1 everywhere gives the original RAPTOR."""
import torch
from core.algorithms.rollout import pick
Q = 65535

class SoftReach:
    """V_h(u, d) = largest product of rho over walks of at most h steps that leave u on day d or later and end at the
    answer in time order before the query day (0 = impossible). Exact, by a cumulative maximum over sorted edges."""
    def __init__(self, env, rho):
        self.env, self.rho = env, rho
        self.r = rho[env.fact].float()
        self.offset = (env.src * (Q + 1)).to(torch.int32)
        self.E = env.num_edges
        self.pos = self.position(env.dst, env.time)

    def position(self, u, day):
        e = self.env
        last = torch.searchsorted(e.key, u * e.span + (e.span - 1 - day), right=True) - 1
        first = torch.searchsorted(e.key, u * e.span)
        return torch.where(last >= first, last, torch.full_like(last, self.E))      # E = column of zeros

    def cummax(self, v):
        s = torch.cummax(v + self.offset, 1).values - self.offset
        return torch.cat([s, torch.zeros_like(s[:, :1])], 1)

    @torch.no_grad()
    def tables(self, answers, query_times):
        e = self.env
        usable = e.time.unsqueeze(0) < query_times.unsqueeze(1)
        final = e.dst.unsqueeze(0) == answers.unsqueeze(1)
        one = (self.r * Q).round().clamp(min=1).to(torch.int32)
        s1 = self.cummax(torch.where(usable & final, one, 0))
        v = torch.where(final, Q, s1[:, self.pos])
        v = torch.where(usable & (v > 0), (self.r * v).round().clamp(min=1).to(torch.int32), 0)
        return [None, s1, self.cummax(v)]

    def labels(self, actions, facts, tables, hops_left, here, answers):
        u, day = actions[:, :, 1], actions[:, :, 2]
        done = u == answers.unsqueeze(1)
        value = done.float()
        if hops_left:
            value = torch.maximum(value, tables[hops_left].gather(1, self.position(u, day)).float() / Q)
        value = value * torch.where(facts >= 0, self.rho[facts.clamp(min=0)], 0.0)
        arrived = here == answers
        value[:, 1:] = value[:, 1:].masked_fill(arrived.unsqueeze(1), 0.0)
        value[:, 0] = arrived.float()
        return value

def soft_supervised_loss(agent, env, cfg, reach, src, rel, answers, time):
    tables = reach.tables(answers, time)
    here, now = src, torch.zeros_like(time)
    past_e, past_r, losses = [src], [], []
    for step in range(cfg["path_length"]):
        actions, facts = env.next_actions(here, now, time, cfg["max_action_num"], past_e, past_r)
        labels = reach.labels(actions, facts, tables, cfg["path_length"] - step - 1, here, answers)
        loss, choice, _ = agent.SL_forward(src, rel, time, here, now, actions, past_e, past_r, SL_labels=labels)
        r, here, now = pick(actions, choice)
        past_e, past_r = past_e + [here], past_r + [r]
        losses.append(loss)
    agent.reasoner.reset_hiddenx()
    return torch.stack(losses).sum(), (here == answers).float().mean()

def soft_sample_walk(agent, env, cfg, rho, src, rel, time):
    here, now = src, torch.zeros_like(time)
    past_e, past_r = [src], []
    losses, logits, values, product = [], [], [], torch.ones(len(src), device=src.device)
    for _ in range(cfg["path_length"]):
        actions, facts = env.next_actions(here, now, time, cfg["max_action_num"], past_e, past_r)
        loss, choice, log_prob, value, _ = agent(src, rel, time, here, now, actions, past_e, past_r)
        f = facts.gather(1, choice.view(-1, 1)).squeeze(1)
        product = product * torch.where(f >= 0, rho[f.clamp(min=0)], 1.0)
        r, here, now = pick(actions, choice)
        past_e, past_r = past_e + [here], past_r + [r]
        losses.append(loss); logits.append(log_prob); values.append(value)
    agent.reasoner.reset_hiddenx()
    return losses, logits, values, here, product
