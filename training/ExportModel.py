import torch
import numpy as np
from Agent import Agent

agent = Agent(action_dim=12)
ckpt = torch.load("checkpoints/model_stopped_k20_scramble.pt", map_location="cpu")
agent.online.load_state_dict(ckpt["online_state_dict"])
net = agent.online.cpu().eval()

B = 1
dummy = (
    torch.randint(0, 8,  (B, 8),  dtype=torch.long),   # corner_ids
    torch.randint(0, 3,  (B, 8),  dtype=torch.long),   # corner_orients
    torch.randint(0, 12, (B, 12), dtype=torch.long),   # edge_ids
    torch.randint(0, 2,  (B, 12), dtype=torch.long),   # edge_orients
    torch.randint(0, 13, (B,),    dtype=torch.long),   # last_action
)
names = ["corner_ids", "corner_orients", "edge_ids", "edge_orients", "last_action"]

torch.onnx.export(
    net, dummy, "cube_model.onnx",
    input_names=names, output_names=["q_values"],
    dynamic_axes={n: {0: "batch"} for n in names + ["q_values"]},
    opset_version=17,
)

