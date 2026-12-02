"""Run one experimental Mortal game; failures are not counted as results."""
import json
import torch
from env_adapter import MatchAdapter
from match_agents import BaselineAgent
from mortal_bridge import MortalBridge
from play_match import match_result

torch.set_num_threads(1)
game = MatchAdapter(42)
agents = {p: BaselineAgent('shanten', 42 + p) for p in range(1, 4)}
mortal = MortalBridge(0)
while not game.env.done():
    views = game.views()
    choices = {p: mortal.choose(v, game.env.mjai_log) if p == 0 else agents[p].choose(v)
               for p, v in views.items()}
    game.step(choices)
print(json.dumps(match_result(game), indent=2))
