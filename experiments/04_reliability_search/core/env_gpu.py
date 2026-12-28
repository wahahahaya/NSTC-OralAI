"""Action space of the RAPTOR agent, computed on the GPU. Same rules as TKG_RL/model/environment.py."""
import torch


class GpuEnv:
    def __init__(self, facts, num_ent, num_rel, device, window=600):
        facts = torch.as_tensor(facts, dtype=torch.long, device=device)
        n = len(facts)
        self.num_ent, self.num_rel, self.window, self.device = num_ent, num_rel, window, device
        self.NO_OP, self.ePAD, self.rPAD, self.tPAD = num_rel, num_ent, num_rel * 2 + 1, 0
        s, r, o, t = facts.unbind(1)
        src, dst = torch.cat([s, o]), torch.cat([o, s])
        rel, time = torch.cat([r, r + num_rel + 1]), torch.cat([t, t])
        fact = torch.arange(n, device=device).repeat(2)
        self.span = int(time.max()) + 2 if n else 2
        key = src * self.span + (self.span - 1 - time)                  # entity, then newest first
        key, order = torch.sort(key, stable=True)
        self.key = key
        self.src, self.dst, self.rel, self.time, self.fact = src[order], dst[order], rel[order], time[order], fact[order]
        self.num_edges = len(key)

    def next_actions(self, entities, times, query_times, max_action_num, past_entities, past_relations):
        """Returns actions [B, K, 3] = (relation, entity, day) and the fact index of each action (-1 = none)."""
        batch, slots = len(entities), max_action_num - 1
        qt = query_times.clamp(max=self.span - 1)
        first = torch.searchsorted(self.key, entities * self.span + (self.span - 1 - qt), right=True)
        last = torch.searchsorted(self.key, entities * self.span + (self.span - 1 - times.clamp(max=self.span - 1)), right=True)
        if past_relations:                                              # an agent that stopped stays where it is
            last = torch.where(past_relations[-1] == self.NO_OP, first, last)
        width = min(self.window, max(int((last - first).max().clamp(min=1)), 1))
        idx = first.unsqueeze(1) + torch.arange(width, device=self.device)
        valid = idx < last.unsqueeze(1)
        idx = idx.clamp(max=max(self.num_edges - 1, 0))
        dst = self.dst[idx]
        for past in past_entities:
            valid &= dst != past.unsqueeze(1)
        position = valid.cumsum(1)
        keep = valid & (position <= slots)
        row, col = keep.nonzero(as_tuple=True)
        slot, edge = position[row, col], idx[row, col]
        actions = torch.empty((batch, max_action_num, 3), dtype=torch.long, device=self.device)
        actions[:, :, 0], actions[:, :, 1], actions[:, :, 2] = self.rPAD, self.ePAD, self.tPAD
        facts = torch.full((batch, max_action_num), -1, dtype=torch.long, device=self.device)
        actions[:, 0, 0], actions[:, 0, 1], actions[:, 0, 2] = self.NO_OP, entities, times
        actions[row, slot, 0], actions[row, slot, 1], actions[row, slot, 2] = self.rel[edge], self.dst[edge], self.time[edge]
        facts[row, slot] = self.fact[edge]
        return actions, facts

    @torch.no_grad()
    def reachability(self, answers, query_times, hops=2):
        """table[h][q, u] = latest day on which a walk of at most h steps may leave u and still reach the answer
        in time order; -1 = impossible. For h = 0 only the answer itself counts."""
        q = len(answers)
        table = torch.full((hops + 1, q, self.num_ent + 1), -1, dtype=torch.int16, device=self.device)
        table[:, torch.arange(q, device=self.device), answers] = query_times.to(torch.int16).unsqueeze(0)
        usable = self.time.unsqueeze(0) < query_times.unsqueeze(1)
        time = self.time.to(torch.int16).unsqueeze(0).expand(q, -1)
        src = self.src.unsqueeze(0).expand(q, -1)
        for h in range(1, hops + 1):
            ok = usable & (time <= table[h - 1][:, self.dst])
            table[h].scatter_reduce_(1, src, torch.where(ok, time, torch.full_like(time, -1)), reduce="amax")
            table[h] = torch.maximum(table[h], table[h - 1])
        return table
