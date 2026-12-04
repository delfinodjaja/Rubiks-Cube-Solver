import argparse
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import rubik_cpp
from Agent import Agent

NUM_ACTIONS = 12
NONE_ACTION = 12  # "no previous action" token; now fed to the network ALWAYS (last action is masked)
HIST_LEN = 1


# ----------------------------------------------------------------------------
# C++ helpers (used for scrambling, table building and verification only)
# ----------------------------------------------------------------------------
def build_inverse_action_map(sample_cube):
    names = sample_cube.action_names
    if callable(names):
        names = names()
    names = list(names)

    def inverse_name(name):
        if name.endswith("2"):
            return name
        if name.endswith("'"):
            return name[:-1]
        return name + "'"

    name_to_index = {n: i for i, n in enumerate(names)}
    return [name_to_index[inverse_name(n)] for n in names]


def _build_action_name_to_index(sample_cube):
    names = sample_cube.action_names
    if callable(names):
        names = names()
    return {n: i for i, n in enumerate(names)}


_ACTION_NAME_TO_INDEX = _build_action_name_to_index(rubik_cpp.Rubik())


def _last_atomic_action_index(move_name):
    face = move_name[0]
    modifier = move_name[1:] if len(move_name) > 1 else ""
    if modifier == "2":
        modifier = ""
    return _ACTION_NAME_TO_INDEX[face + modifier]


def make_scrambled_cube(depth):
    cube = rubik_cpp.Rubik()
    cube.reset()
    if depth == 0:
        return cube, None
    moves = cube.scramble(depth)
    return cube, _last_atomic_action_index(moves[-1])


# ----------------------------------------------------------------------------
# State <-> tensor conversion.
# Unified layout: 20 "slots": 0..7 corners, 8..19 edges (edge ids offset by 8).
# ----------------------------------------------------------------------------
def raw_to_tensors(raw_batch, device):
    raw = torch.as_tensor(np.asarray(raw_batch, dtype=np.int64), device=device)
    if raw.dim() == 1:
        raw = raw.unsqueeze(0)
    corner_ids, corner_ori = raw[:, 0:16:2], raw[:, 1:16:2]
    edge_ids, edge_ori = raw[:, 16:40:2], raw[:, 17:40:2]
    ids = torch.cat([corner_ids, edge_ids + 8], dim=1)   # [B, 20]
    ori = torch.cat([corner_ori, edge_ori], dim=1)       # [B, 20]
    return ids, ori


def to_net_inputs(ids, ori, last, mask=None):
    """Tuple in the order Agent.online expects. ids/ori: [B,20] or histories [B,T,20]."""
    return ids[..., :8], ori[..., :8], ids[..., 8:] - 8, ori[..., 8:], last, mask


def make_state_batch(ids, ori, last, mask=None):
    return {
        "corner_ids": ids[..., :8],
        "corner_orients": ori[..., :8],
        "edge_ids": ids[..., 8:] - 8,
        "edge_orients": ori[..., 8:],
        "last_action": last,
        "mask": mask,
    }


def net_forward(net, inputs, chunk=4096):
    """Run the network over a big batch in chunks (histories are memory hungry). No-grad use only."""
    n = inputs[0].shape[0]
    if n <= chunk:
        return net(*inputs)
    outs = [net(*[None if x is None else x[i:i + chunk] for x in inputs]) for i in range(0, n, chunk)]
    return torch.cat(outs)


# ----------------------------------------------------------------------------
# Histories: [B, T, 20] states, oldest -> newest (current last), left-padded, mask = real steps.
# Sliding window: push_history drops the oldest step once all T steps are real.
# ----------------------------------------------------------------------------
def init_history(ids, ori):
    B, dev = ids.shape[0], ids.device
    h_ids = torch.arange(20, device=dev).repeat(B, HIST_LEN, 1)   # pad = solved state (masked anyway)
    h_ori = torch.zeros(B, HIST_LEN, 20, dtype=torch.long, device=dev)
    h_mask = torch.zeros(B, HIST_LEN, dtype=torch.bool, device=dev)
    h_ids[:, -1], h_ori[:, -1], h_mask[:, -1] = ids, ori, True
    return h_ids, h_ori, h_mask


def push_history(h_ids, h_ori, h_mask, new_ids, new_ori):
    h_ids = torch.cat([h_ids[:, 1:], new_ids.unsqueeze(1)], 1)
    h_ori = torch.cat([h_ori[:, 1:], new_ori.unsqueeze(1)], 1)
    h_mask = torch.cat([h_mask[:, 1:], torch.ones_like(h_mask[:, :1])], 1)
    return h_ids, h_ori, h_mask


def make_scrambled_batch(depths, device):
    raws = []
    for d in depths:
        cube, _ = make_scrambled_cube(d)          # scramble's last move is discarded
        raws.append(cube.get_state_vector())
    ids, ori = raw_to_tensors(raws, device)
    last = torch.full((len(depths),), NONE_ACTION, dtype=torch.long, device=device)
    return ids, ori, last


# ----------------------------------------------------------------------------
# GPU cube: all 12 moves applied to a whole batch with tensor indexing
# ----------------------------------------------------------------------------
class GPUCube:
    def __init__(self, device):
        self.device = device
        tab, delta = [], []
        cube = rubik_cpp.Rubik()
        for a in range(NUM_ACTIONS):
            cube.reset()
            cube.apply_action_index(a)
            ids, ori = raw_to_tensors(cube.get_state_vector(), "cpu")
            tab.append(ids[0])
            delta.append(ori[0])
        self.tab = torch.stack(tab).to(device)        # [12, 20]
        self.delta = torch.stack(delta).to(device)    # [12, 20]
        self.mod = torch.tensor([3] * 8 + [2] * 12, device=device)
        self.solved_ids = torch.arange(20, device=device)
        self.inv = torch.tensor(build_inverse_action_map(rubik_cpp.Rubik()),
                                dtype=torch.long, device=device)   # [12] inverse of each action
        self.mode = "slot"

    def expand(self, ids, ori):
        """ids, ori: [B, 20] -> all 12 successors, each [B, 12, 20]."""
        if self.mode == "slot":
            # vector is indexed by slot: slot j now holds what was in slot tab[a, j]
            new_ids = ids[:, self.tab]
            new_ori = (ori[:, self.tab] + self.delta) % self.mod
        else:
            # vector is indexed by piece: piece i moves to slot tab[a, i]
            new_ids = self.tab[:, ids].permute(1, 0, 2)
            d = self.delta[:, ids].permute(1, 0, 2)
            new_ori = (ori.unsqueeze(1) + d) % self.mod
        return new_ids, new_ori

    def is_solved(self, ids, ori):
        return ((ids == self.solved_ids) & (ori == 0)).all(-1)

    def potential(self, ids, ori):
        return ((ids == self.solved_ids) & (ori == 0)).sum(-1)

    def verify(self, trials=300, max_depth=12):
        """Compare tensor moves against the C++ simulator. Picks the right convention."""
        inv = build_inverse_action_map(rubik_cpp.Rubik())
        befores, afters = [], []
        for _ in range(trials):
            cube = rubik_cpp.Rubik()
            cube.reset()
            cube.scramble(random.randint(1, max_depth))
            before = list(cube.get_state_vector())
            befores.append(before)
            for a in range(NUM_ACTIONS):
                cube.apply_action_index(a)
                afters.append(list(cube.get_state_vector()))
                cube.apply_action_index(inv[a])
            assert list(cube.get_state_vector()) == before, "undo did not restore state"

        b_ids, b_ori = raw_to_tensors(befores, self.device)
        a_ids, a_ori = raw_to_tensors(afters, self.device)
        a_ids = a_ids.view(trials, NUM_ACTIONS, 20)
        a_ori = a_ori.view(trials, NUM_ACTIONS, 20)

        for mode in ("slot", "piece"):
            self.mode = mode
            n_ids, n_ori = self.expand(b_ids, b_ori)
            if torch.equal(n_ids, a_ids) and torch.equal(n_ori, a_ori):
                print(f"GPUCube verified against C++ (convention: {mode})")
                return
        raise RuntimeError("GPU move tables do not match C++ simulator; check state convention")


# ----------------------------------------------------------------------------
# Training histories (mix of reversed scramble paths and the agent's own rollouts)
# ----------------------------------------------------------------------------
def scramble_actions(depth):
    """C++ scramble -> list of atomic action indices (a half turn 'X2' = two 'X'), plus final raw state."""
    cube = rubik_cpp.Rubik()
    cube.reset()
    acts = []
    for mv in cube.scramble(depth):
        mod = mv[1:]
        a = _ACTION_NAME_TO_INDEX[mv[0] + ("" if mod == "2" else mod)]
        acts += [a, a] if mod == "2" else [a]
    return acts, list(cube.get_state_vector())


@torch.no_grad()
def replay_paths(gc, acts_list):
    """Replay action lists on the GPU. Returns path ids/ori [B, M+1, 20] (index 0 = solved; a path
    stays at its final state after its last move) and atomic move counts m [B]."""
    dev, B = gc.device, len(acts_list)
    m = torch.tensor([len(a) for a in acts_list], device=dev)
    M = int(m.max())
    A = np.full((B, M), -1, dtype=np.int64)
    for i, a in enumerate(acts_list):
        A[i, :len(a)] = a
    A = torch.from_numpy(A).to(dev)

    ids = gc.solved_ids.repeat(B, 1)
    ori = torch.zeros(B, 20, dtype=torch.long, device=dev)
    P_ids, P_ori = [ids], [ori]
    ar = torch.arange(B, device=dev)
    for t in range(M):
        n_ids, n_ori = gc.expand(ids, ori)
        sel = A[:, t].clamp(min=0)
        valid = (A[:, t] >= 0).unsqueeze(1)
        ids = torch.where(valid, n_ids[ar, sel], ids)
        ori = torch.where(valid, n_ori[ar, sel], ori)
        P_ids.append(ids)
        P_ori.append(ori)
    return torch.stack(P_ids, 1), torch.stack(P_ori, 1), m


def verify_replay(gc, trials=100, depth=20):
    """Check that replaying scramble moves on the GPU lands on the C++ scrambled state."""
    out = [scramble_actions(depth) for _ in range(trials)]
    P_ids, P_ori, _ = replay_paths(gc, [a for a, _ in out])
    f_ids, f_ori = raw_to_tensors([s for _, s in out], gc.device)
    assert torch.equal(P_ids[:, -1], f_ids) and torch.equal(P_ori[:, -1], f_ori), \
        "scramble replay on GPU does not match C++ scramble"
    print("Scramble replay verified against C++")


@torch.no_grad()
def make_path_histories(gc, depths, start_frac=0.3):
    """History = the states a perfect solver would have visited: start state s_m, ..., current s_j.
    Current position j is the start state w.p. start_frac, else uniform in 1..m."""
    dev = gc.device
    P_ids, P_ori, m = replay_paths(gc, [scramble_actions(d)[0] for d in depths])
    B, M1 = P_ids.shape[:2]
    j = (torch.rand(B, device=dev) * m).long() + 1
    j = torch.where(torch.rand(B, device=dev) < start_frac, m, j)

    offs = torch.arange(HIST_LEN - 1, -1, -1, device=dev)       # oldest step is farthest along the scramble
    pos = j.unsqueeze(1) + offs.unsqueeze(0)                    # [B, T]
    mask = pos <= m.unsqueeze(1)
    pos = pos.clamp(max=M1 - 1)
    ar = torch.arange(B, device=dev).unsqueeze(1)
    h_ids = torch.where(mask.unsqueeze(-1), P_ids[ar, pos], gc.solved_ids)
    h_ori = torch.where(mask.unsqueeze(-1), P_ori[ar, pos], torch.zeros_like(P_ori[ar, pos]))
    return h_ids, h_ori, mask, j


@torch.no_grad()
def make_rollout_histories(agent, gc, depths, max_steps=30):
    """History = start state followed by r (1..max_steps) greedy moves of the current agent.
    Longer than HIST_LEN rollouts exercise the sliding window."""
    dev = agent.device
    ids, ori, last = make_scrambled_batch(depths, dev)
    h_ids, h_ori, h_mask = init_history(ids, ori)
    B = len(depths)
    r = torch.randint(1, max_steps + 1, (B,), device=dev)
    ar = torch.arange(B, device=dev)

    agent.online.eval()
    for t in range(int(r.max())):
        a = agent.online(*to_net_inputs(h_ids, h_ori, last, h_mask)).argmax(1)
        n_ids, n_ori = gc.expand(h_ids[:, -1], h_ori[:, -1])
        n_ids, n_ori = n_ids[ar, a], n_ori[ar, a]
        upd = (r > t) & ~gc.is_solved(n_ids, n_ori)       # stop a rollout before it reaches solved
        p_ids, p_ori, p_mask = push_history(h_ids, h_ori, h_mask, n_ids, n_ori)
        h_ids = torch.where(upd.view(-1, 1, 1), p_ids, h_ids)
        h_ori = torch.where(upd.view(-1, 1, 1), p_ori, h_ori)
        h_mask = torch.where(upd.view(-1, 1), p_mask, h_mask)
    agent.online.train()

    k_eff = torch.tensor(depths, device=dev) + r          # loose but valid upper bound on distance
    return h_ids, h_ori, h_mask, k_eff


def make_history_batch(agent, gc, depths, rollout_frac=0.0):
    dev = agent.device
    n_roll = int(len(depths) * rollout_frac)
    n_path = len(depths) - n_roll
    parts = []
    if n_path > 0:
        parts.append(make_path_histories(gc, depths[:n_path]))
    if n_roll > 0:
        parts.append(make_rollout_histories(agent, gc, depths[n_path:]))
    h_ids, h_ori, h_mask, k = (torch.cat(x, 0) for x in zip(*parts))
    last = torch.full((len(depths),), NONE_ACTION, dtype=torch.long, device=dev)
    return h_ids, h_ori, h_mask, last, k


# ----------------------------------------------------------------------------
# Training targets
# ----------------------------------------------------------------------------
@torch.no_grad()
def compute_targets(agent, gc, ids, ori, gamma, reward_mode="step", k=None, mask=None):
    """
    reward_mode:
      "step"     - pure cost-to-go: -1 per move, 0 beyond the solved state.
                   Q(s,a) ~ -(moves remaining), so the target itself encodes distance.
      "shaped"   - step cost + scaled potential shaping (potential = 0 at solved)
      "terminal" - sparse: +20 on reaching the solved state, -0.5 otherwise

    k: optional LongTensor [B], number of scramble moves that produced each state.
       Used (only in "step" mode) to enforce max_a Q(s,a) >= -(cost of k moves),
       since a state k moves from solved is at most k moves away.
    """
    B, T = ids.shape[:2]                                          # ids/ori: histories [B, T, 20]
    dev = ids.device
    if mask is None:
        mask = torch.ones(B, T, dtype=torch.bool, device=dev)
    cur_ids, cur_ori = ids[:, -1], ori[:, -1]                     # current state of each history

    new_ids, new_ori = gc.expand(cur_ids, cur_ori)                # [B, 12, 20]
    pot_next = gc.potential(new_ids, new_ori).float()             # [B, 12]
    done = pot_next == 20

    if reward_mode == "step":
        reward = torch.full_like(pot_next, -1.0)
    elif reward_mode == "shaped":
        pot_cur = gc.potential(cur_ids, cur_ori).float().unsqueeze(1)     # [B, 1]
        pot_next_eff = torch.where(done, torch.zeros_like(pot_next), pot_next)
        reward = -1.0 + 0.1 * (gamma * pot_next_eff - pot_cur)
    elif reward_mode == "terminal":
        reward = torch.where(done, torch.full_like(pot_next, 20.0), torch.full_like(pot_next, -0.5))
    else:
        raise ValueError(f"unknown reward_mode: {reward_mode}")

    # successor history for every action: slide the window by one and append the successor state
    def succ(h, new):
        return torch.cat([h[:, 1:].unsqueeze(1).expand(B, NUM_ACTIONS, T - 1, *h.shape[2:]),
                          new.unsqueeze(2)], dim=2).reshape(B * NUM_ACTIONS, T, *h.shape[2:])

    s_ids, s_ori = succ(ids, new_ids), succ(ori, new_ori)
    s_mask = torch.cat([mask[:, 1:].unsqueeze(1).expand(B, NUM_ACTIONS, T - 1),
                        torch.ones(B, NUM_ACTIONS, 1, dtype=torch.bool, device=dev)],
                       dim=2).reshape(B * NUM_ACTIONS, T)
    last = torch.full((B * NUM_ACTIONS,), NONE_ACTION, dtype=torch.long, device=dev)
    net_in = to_net_inputs(s_ids, s_ori, last, s_mask)

    online_q = net_forward(agent.online, net_in)
    next_a = online_q.argmax(1, keepdim=True)
    tq = net_forward(agent.target, net_in)
    target_q = tq.gather(1, next_a).squeeze(1).view(B, NUM_ACTIONS)

    targets = torch.where(done, reward, reward + gamma * target_q)   # [B, 12]

    # ---- depth clamp: cost-to-go can never exceed the scramble depth ----
    if k is not None and reward_mode == "step":
        kf = k.to(dev).float()                                       # [B]
        if gamma < 1.0:
            bound = -(1.0 - gamma ** kf) / (1.0 - gamma)             # [B]
        else:
            bound = -kf
        bound = bound.unsqueeze(1)                                   # [B, 1]

        best = targets.argmax(1, keepdim=True)                       # [B, 1]
        is_best = torch.zeros_like(targets, dtype=torch.bool).scatter_(1, best, True)
        apply = is_best & (kf.unsqueeze(1) > 0)                      # skip k=0 (already solved)
        targets = torch.where(apply, torch.maximum(targets, bound), targets)

    return targets

# ----------------------------------------------------------------------------
# Lockstep batched judge (all trials advance together)
# ----------------------------------------------------------------------------
@torch.no_grad()
def judge(agent, gc, n, k=100, threshold=0.80, move_cap_multiplier=4):
    move_cap = min(move_cap_multiplier * n, 100)
    dev = agent.device
    agent.online.eval()

    ids, ori, last = make_scrambled_batch([n] * k, dev)   # last is all NONE_ACTION
    h_ids, h_ori, h_mask = init_history(ids, ori)         # history grows as moves are made, slides past HIST_LEN
    solved = torch.zeros(k, dtype=torch.bool, device=dev)
    active = torch.ones(k, dtype=torch.bool, device=dev)

    for _ in range(move_cap):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        c_h_ids, c_h_ori, c_h_mask, c_last = h_ids[idx], h_ori[idx], h_mask[idx], last[idx]

        q = agent.online(*to_net_inputs(c_h_ids, c_h_ori, c_last, c_h_mask))
        a = q.argmax(1)

        n_ids, n_ori = gc.expand(c_h_ids[:, -1], c_h_ori[:, -1])
        ar = torch.arange(idx.numel(), device=dev)
        c_ids, c_ori = n_ids[ar, a], n_ori[ar, a]

        h_ids[idx], h_ori[idx], h_mask[idx] = push_history(c_h_ids, c_h_ori, c_h_mask, c_ids, c_ori)  # last stays NONE_ACTION

        done = gc.is_solved(c_ids, c_ori)
        solved[idx[done]] = True
        active[idx[done]] = False

    agent.online.train()
    rate = solved.float().mean().item()
    return rate, rate >= threshold

@torch.no_grad()
def judge_beam(agent, gc, n, k=100, beam_width=8, threshold=0.80, move_cap_multiplier=4):
    dev, W = agent.device, beam_width
    move_cap = min(move_cap_multiplier * n, 100)
    agent.online.eval()

    ids0, ori0, _ = make_scrambled_batch([n] * k, dev)
    cur_ids = ids0.unsqueeze(1).repeat(1, W, 1)             # [k, W, 20]
    cur_ori = ori0.unsqueeze(1).repeat(1, W, 1)
    alive = torch.zeros(k, W, dtype=torch.bool, device=dev)
    alive[:, 0] = True                                      # only one real beam at the start
    solved = torch.zeros(k, dtype=torch.bool, device=dev)
    hash_w = torch.randint(1, 2**62, (20,), device=dev, dtype=torch.long)
    kk = torch.arange(k, device=dev).unsqueeze(1)
    B = k * W
    last = torch.full((B,), NONE_ACTION, dtype=torch.long, device=dev)   # always NONE, as in training
    mask = torch.ones(B, 1, dtype=torch.bool, device=dev)

    # closed set per sample: sorted hashes of every state any beam has held (incl. start)
    start_h = ((ids0 * 3 + ori0) * hash_w).sum(-1, keepdim=True)         # [k, 1]
    closed = start_h.clone()                                             # [k, H], kept sorted

    for _ in range(move_cap):
        if solved.all() or not alive.any():
            break
        f_ids, f_ori = cur_ids.reshape(B, 20), cur_ori.reshape(B, 20)
        q = net_forward(agent.online, to_net_inputs(f_ids.unsqueeze(1), f_ori.unsqueeze(1), last, mask)
                        ).view(k, W, NUM_ACTIONS)

        n_ids, n_ori = gc.expand(f_ids, f_ori)              # [B, 12, 20]

        # solve check over ALL successors of live beams
        done = gc.is_solved(n_ids, n_ori).view(k, W, NUM_ACTIONS) & alive.unsqueeze(-1)
        solved |= done.flatten(1).any(1)

        # rank by q only
        sc = q.masked_fill(~alive.unsqueeze(-1), float("-inf")).view(k, W * NUM_ACTIONS)

        # hashes of all successors
        h = ((n_ids * 3 + n_ori) * hash_w).sum(-1).view(k, W * NUM_ACTIONS)

        # closed-set filter: drop successors already visited in any earlier step
        pos = torch.searchsorted(closed, h).clamp_(max=closed.shape[1] - 1)
        seen = closed.gather(1, pos) == h
        sc = sc.masked_fill(seen, float("-inf"))

        # within-step dedupe, keeping the best-scoring copy
        o1 = sc.argsort(1, descending=True)
        h2, o2 = h.gather(1, o1).sort(dim=1, stable=True)
        dup_sorted = torch.zeros_like(h2, dtype=torch.bool)
        dup_sorted[:, 1:] = h2[:, 1:] == h2[:, :-1]
        dup = torch.zeros_like(dup_sorted).scatter_(1, o1.gather(1, o2), dup_sorted)
        sc = sc.masked_fill(dup, float("-inf"))

        topv, topi = sc.topk(W, dim=1)
        beam_idx, act_idx = topi // NUM_ACTIONS, topi % NUM_ACTIONS
        cur_ids = n_ids.view(k, W, NUM_ACTIONS, 20)[kk, beam_idx, act_idx]
        cur_ori = n_ori.view(k, W, NUM_ACTIONS, 20)[kk, beam_idx, act_idx]
        alive = torch.isfinite(topv) & ~solved.unsqueeze(1)  # solved samples stop expanding

        # add the admitted states to the closed set (dead slots get a harmless duplicate)
        new_h = h.gather(1, topi)
        new_h = torch.where(torch.isfinite(topv), new_h, start_h.expand(-1, W))
        closed = torch.cat([closed, new_h], dim=1).sort(dim=1).values

    agent.online.train()
    rate = solved.float().mean().item()
    return rate, rate >= threshold

# ----------------------------------------------------------------------------
# Checkpoints / curriculum
# ----------------------------------------------------------------------------
def save_checkpoint(agent, k, step, tag=None):
    os.makedirs("checkpoints", exist_ok=True)
    name = tag if tag is not None else k
    path = f"checkpoints/model_{name}_scramble.pt"
    torch.save({
        "online_state_dict": agent.online.state_dict(),
        "target_state_dict": agent.target.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "k": k,
        "step": step,
    }, path)
    print(f"  -> checkpoint saved to {path}")


def load_checkpoint(path, agent):
    ckpt = torch.load(path, map_location=agent.device)
    agent.online.load_state_dict(ckpt["online_state_dict"])
    agent.target.load_state_dict(ckpt["target_state_dict"])
    agent.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    k = ckpt.get("k", 1)
    step = ckpt.get("step", 0)
    print(f"  -> resumed from {path} (k_max={k}, step={step})")
    return k, step


def sample_curriculum_depths(batch_size, k_max, frontier_weight=0.7):
    depths = []
    for _ in range(batch_size):
        if k_max == 1 or random.random() < frontier_weight:
            depths.append(k_max)
        else:
            depths.append(random.randint(max(1,k_max-3), k_max))
    return depths

def judge_sweep(k_max, agent, threshold, gc):
    focus = []
    focus_minor = []
    focus_rates = []
    rates = []
    for depth in range(1, k_max + 1):
        rate, _ = judge_beam(agent, gc, n=depth, k=400, beam_width=100, threshold=0.95, move_cap_multiplier=4)

        rates.append(rate)
        if rate < 0.65:
            focus.append(depth)
            focus_rates.append(rate)
        else:
            focus_minor.append(depth)

    bump = rates[-1] >= threshold
    return bump, focus, focus_rates, focus_minor

def sample_curriculum_focus(batch_size, focus, minor):
    depths = []
    focus_sample = focus[:2]
    for _ in range(batch_size):
        pool = focus_sample if (random.random() <= 0.6 and focus_sample) else minor
        if not pool:
            pool = focus_sample or minor
        depths.append(random.choice(pool))
    return depths


# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
def train(resume_path=None):
    agent = Agent(action_dim=12)
    agent.epsilon = 0.0
    GAMMA = agent.gamma
    dev = agent.device

    gc = GPUCube(dev)
    gc.verify()
    verify_replay(gc)

    BATCH_SIZE = 1024
    JUDGE_EVERY_STEPS = 1000
    JUDGE_THRESHOLD = 0.51        # bump threshold for every depth below MAX_K
    FINAL_JUDGE_THRESHOLD = 0.90  # stricter bar at the final depth
    MAX_K = 20
    LOG_EVERY = 1000

    # ---- target refresh rule (raw loss) ----
    LOSS_THRESH = 0.15            # refresh when smoothed loss drops below this (RMS error ~0.22)
    MIN_INTERVAL = 300            # never refresh sooner than this
    MAX_INTERVAL = 2000           # always refresh by this point
    EMA_DECAY = 0.98

    k_max = 20
    step = 0
    if resume_path is not None:
        k_max, step = load_checkpoint(resume_path, agent)

    def handle_interrupt(sig, frame):
        print("\nInterrupted - saving current state...")
        save_checkpoint(agent, k_max, step, tag=f"stopped_k{k_max}")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_interrupt)

    last_update, loss_ema = step, None
    t0 = time.perf_counter()
    focus = list(range(1, k_max + 1))
    minor = list(range(1, k_max + 1))

    while k_max <= MAX_K:
        depths = sample_curriculum_focus(BATCH_SIZE, focus, minor)
        ids, ori, mask, last, k_batch = make_history_batch(agent, gc, depths)

        target_tensor = compute_targets(agent, gc, ids, ori, GAMMA,
                                        reward_mode="step", k=k_batch, mask=mask)
        state_batch = make_state_batch(ids, ori, last, mask)
        loss = agent.train_step_lookahead(state_batch, target_tensor)

        lv = float(loss)
        loss_ema = lv if loss_ema is None else EMA_DECAY * loss_ema + (1 - EMA_DECAY) * lv
        since = step - last_update

        converged = since >= MIN_INTERVAL and loss_ema < LOSS_THRESH
        if converged or since >= MAX_INTERVAL:
            agent.update_target()
            print(f"  target refreshed at step {step} (after {since} steps, "
                  f"{'converged' if converged else 'max interval'}, "
                  f"loss_ema={loss_ema:.4f}, raw_loss={lv:.4f})")
            last_update, loss_ema = step, None

        step += 1

        if step % LOG_EVERY == 0:
            mean_q = target_tensor.mean().item()
            max_q = target_tensor.max().item()
            elapsed = time.perf_counter() - t0
            t0 = time.perf_counter()
            print(f"step {step} | k_max={k_max} | loss={lv:.4f} | loss_ema={loss_ema if loss_ema is not None else lv:.4f} | "
                  f"mean_target_q={mean_q:.3f} | max_target_q={max_q:.3f} | lr={agent.current_lr()} | "
                  f"{elapsed / LOG_EVERY:.3f}s/step")

        if step % JUDGE_EVERY_STEPS == 0:
            threshold = FINAL_JUDGE_THRESHOLD if k_max == MAX_K else JUDGE_THRESHOLD
            bump, focus, rates, minor = judge_sweep(k_max, agent, threshold, gc)
            print("focus:", focus[:2])
            print("rates:", [round(r, 2) for r in rates])
            if bump:
                save_checkpoint(agent, k_max, step)
                k_max += 1
                print(f"  -> curriculum advanced to depth {k_max}")

if __name__ == "__main__":
    RESUME_PATH = "checkpoints/model_stopped_k20_scramble.pt"
    train(resume_path=RESUME_PATH)