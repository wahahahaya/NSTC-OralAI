"""Walks of the RAPTOR agent: supervised pretraining, sampling for A2C, and beam search with evidence reliability."""
import torch
import torch.nn.functional as F


def pick(actions, index):
    return actions.gather(1, index.view(-1, 1, 1).expand(-1, 1, 3)).squeeze(1).unbind(1)


def sample_walk(agent, env, cfg, src, rel, time):
    """One sampled walk per query (reinforcement learning)."""
    here, now = src, torch.zeros_like(time)
    past_e, past_r = [src], []
    losses, logits, values = [], [], []
    for _ in range(cfg["path_length"]):
        actions, _ = env.next_actions(here, now, time, cfg["max_action_num"], past_e, past_r)
        loss, choice, log_prob, value, _ = agent(src, rel, time, here, now, actions, past_e, past_r)
        r, here, now = pick(actions, choice)
        past_e, past_r = past_e + [here], past_r + [r]
        losses.append(loss); logits.append(log_prob); values.append(value)
    agent.reasoner.reset_hiddenx()
    return losses, logits, values, here


def reachable_labels(actions, table, hops_left, here, answers):
    """An action is right if, after it, the answer can still be reached in time order with the steps left."""
    q = torch.arange(len(actions), device=actions.device).unsqueeze(1)
    labels = actions[:, :, 2] <= table[hops_left][q, actions[:, :, 1]].long()
    labels &= actions[:, :, 1] != table.shape[2] - 1                     # padding
    arrived = here == answers
    labels[:, 0] = arrived
    labels[:, 1:] &= ~arrived.unsqueeze(1)
    return labels


def supervised_loss(agent, env, cfg, src, rel, answers, time):
    table = env.reachability(answers, time, hops=cfg["path_length"] - 1)
    here, now = src, torch.zeros_like(time)
    past_e, past_r, losses = [src], [], []
    for step in range(cfg["path_length"]):
        actions, _ = env.next_actions(here, now, time, cfg["max_action_num"], past_e, past_r)
        labels = reachable_labels(actions, table, cfg["path_length"] - step - 1, here, answers)
        loss, choice, _ = agent.SL_forward(src, rel, time, here, now, actions, past_e, past_r, SL_labels=labels.long())
        r, here, now = pick(actions, choice)
        past_e, past_r = past_e + [here], past_r + [r]
        losses.append(loss)
    agent.reasoner.reset_hiddenx()
    return torch.stack(losses).sum(), (here == answers).float().mean()


@torch.no_grad()
def beam_search(agent, env, cfg, src, rel, time, log_rho=None, strength=0.0, allowed=None):
    """Adds strength * log_rho[fact] to each step (soft) or removes facts with allowed[fact] == False (hard).
    Returns final entities, scores and the fact index used at each step, all [B, beam]."""
    batch, k = len(src), cfg["max_action_num"]
    here, now = src, torch.zeros_like(time)
    past_e, past_r, facts_used = [src], [], []
    score, beams = torch.zeros(batch, 1, device=src.device), 1
    q_src, q_rel, q_time = src, rel, time
    for _ in range(cfg["path_length"]):
        actions, facts = env.next_actions(here, now, q_time, k, past_e, past_r)
        _, _, log_prob, _, _ = agent(q_src, q_rel, q_time, here, now, actions, past_e, past_r)
        log_prob = log_prob.masked_fill(actions[:, :, 0] == env.rPAD, -1e9)
        real = facts >= 0
        if log_rho is not None:
            log_prob = log_prob + strength * torch.where(real, log_rho[facts.clamp(min=0)], 0.0)
        if allowed is not None:
            log_prob = log_prob.masked_fill(real & ~allowed[facts.clamp(min=0)], -1e9)
        total = (score.unsqueeze(2) + log_prob.view(batch, beams, k)).view(batch, -1)
        new_beams = min(cfg["beam_size"], total.shape[1])
        score, top = torch.topk(total, new_beams, dim=1)
        base = torch.arange(batch, device=src.device).unsqueeze(1) * beams
        parent, flat = (base + top // k).view(-1), (base * k + top).view(-1)
        chosen = actions.view(-1, 3)[flat]
        past_e = [p[parent] for p in past_e] + [chosen[:, 1]]
        past_r = [p[parent] for p in past_r] + [chosen[:, 0]]
        facts_used = [f[parent] for f in facts_used] + [facts.view(-1)[flat]]
        here, now, beams = chosen[:, 1], chosen[:, 2], new_beams
        agent.reasoner.set_hiddenx(agent.reasoner.hx[parent], agent.reasoner.cx[parent])
        q_src, q_rel, q_time = (x.repeat_interleave(beams) for x in (src, rel, time))
    agent.reasoner.reset_hiddenx()
    return here.view(batch, beams), score, torch.stack(facts_used, 1).view(batch, beams, -1)
