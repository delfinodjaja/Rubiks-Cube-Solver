import numpy as np
import torch
import matplotlib.pyplot as plt

from Agent import Agent
from training_gpu import judge, judge_beam, GPUCube

CKPT = "checkpoints/model_stopped_k20_scramble.pt"   # copy your snapshot to a fixed name first

def load_agent(path):
    agent = Agent(action_dim=12)             # same construction as training -> same hidden (64)
    ckpt = torch.load(path, map_location=agent.device)
    agent.online.load_state_dict(ckpt["online_state_dict"])
    agent.target.load_state_dict(ckpt["target_state_dict"])
    agent.online.eval()
    agent.epsilon = 0.0
    n_params = sum(p.numel() for p in agent.online.parameters())
    print(f"loaded {path}: {n_params:,} params")  # sanity check: ~100k means hidden=64
    return agent

agent = load_agent(CKPT)
gc = GPUCube(agent.device)
gc.verify()

N_EVAL = 800
depths = list(range(8, 21))
depths = [6, 8, 10, 14, 18]
greedy, beam = [], []
for d in depths:
    m, _ = judge(agent, gc, d)
    g, _ = judge_beam(agent, gc, n=d, k=N_EVAL, beam_width=100, threshold=0.85,
                      move_cap_multiplier=4)
    b, _ = judge_beam(agent, gc, n=d, k=N_EVAL, beam_width=500, threshold=0.85,
                      move_cap_multiplier=4)
    greedy.append(g); beam.append(b)
    print(f"depth {d}: beam_100={g:.3f}  beam_500={b:.3f} greedy={m:.3f}")

@torch.no_grad()
def mean_value(agent, gc, depth, n=1000):
    captured = []
    def hook(module, args, kwargs):
        if not captured:
            captured.append((tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args),
                             {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}))
    h = agent.online.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        judge(agent, gc, n=depth, k=n, threshold=0.85, move_cap_multiplier=4)
    finally:
        h.remove()
    args, kwargs = captured[0]
    agent.online.eval()                      # judge() leaves the net in train mode
    q = agent.online(*args, **kwargs).max(1).values
    g = agent.gamma
    if g < 1.0:                              # convert discounted value to moves
        v = torch.log(1 + q * (1 - g)) / np.log(g)   # q is negative
    else:
        v = -q
    return v.mean().item(), v.std().item()

results = [mean_value(agent, gc, d) for d in depths]
vals = np.array([r[0] for r in results]); stds = np.array([r[1] for r in results])

def se(p, n): return np.sqrt(np.clip(p * (1 - p), 0, None) / n)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.errorbar(depths, greedy, yerr=[1.96 * se(p, N_EVAL) for p in greedy], marker="o", capsize=3, label="greedy")
ax.errorbar(depths, beam, yerr=[1.96 * se(p, N_EVAL) for p in beam], marker="s", capsize=3, label="beam (w=50)")
ax.set_xlabel("scramble depth"); ax.set_ylabel("success rate"); ax.set_ylim(0, 1.02)
ax.set_title("Success vs depth (95% CI)"); ax.grid(alpha=0.3); ax.legend()

ax = axes[1]
ax.plot(depths, vals, marker="o", label="predicted moves to solve")
ax.fill_between(depths, vals - stds, vals + stds, alpha=0.25)
ax.plot(depths, depths, "--", color="gray", label="y = depth")
ax.set_xlabel("scramble depth"); ax.set_ylabel("predicted moves")
ax.set_title("Value function vs depth"); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig("eval_depth_curves.png", dpi=150); plt.show()

