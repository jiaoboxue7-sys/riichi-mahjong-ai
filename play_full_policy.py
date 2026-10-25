"""Play and verify a full hanchan with a trained all-action policy."""
import argparse
import json
from pathlib import Path

import torch

from full_policy import FullPolicyAgent
from match_agents import BaselineAgent
from play_match import replay_match, run_match


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('defensive_results/best.pth'))
    p.add_argument('--seed', type=int, default=63000)
    p.add_argument('--seat', type=int, choices=range(4), default=0)
    p.add_argument('--all-seats', action='store_true', help='All four seats use the same network')
    p.add_argument('--output', type=Path, default=Path('defensive_results/example_match.json'))
    p.add_argument('--calibration', choices=('raw','platt','isotonic'), default='raw')
    p.add_argument('--calibrator', type=Path, help='Independent validation-fitted JSON; required for Platt/Isotonic')
    args = p.parse_args()
    torch.set_num_threads(2)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if args.calibration != 'raw' or args.calibrator is not None:
        from danger_calibration import CalibrationAgent
        if saved.get('format') != 'frozen-event-ablation-v1' or saved.get('variant') != 'B':
            p.error('Postcalibration is registered for the frozen B checkpoint only')
        model = CalibrationAgent(args.checkpoint,args.calibration,args.calibrator)
    elif saved.get('format') == 'risk-stop-gradient-four-cell-v1':
        from stop_gradient_policy import StopGradientAgent
        model = StopGradientAgent(checkpoint=args.checkpoint)
    elif saved.get('format') == 'frozen-event-ablation-v1':
        from ablation_policy import AblationAgent
        model = AblationAgent(checkpoint=args.checkpoint)
    elif saved.get('format') == 'public-event-multitask-v1':
        from event_policy import EventAgent
        model = EventAgent(checkpoint=args.checkpoint)
    elif saved.get('format') == 'defensive-afterstate-v1':
        from defensive_policy import DefensiveAgent
        model = DefensiveAgent(checkpoint=args.checkpoint)
    else:
        model = FullPolicyAgent(checkpoint=args.checkpoint)
    seats = list(range(4)) if args.all_seats else [args.seat]
    agents = {p: model if p in seats else BaselineAgent() for p in range(4)}
    result = run_match(args.seed, agents, args.output)['result']
    assert replay_match(args.output) == result
    print(json.dumps({'model_seats': seats, 'calibration':args.calibration, 'exact_replay_verified': True,
                      **result}, indent=2))


if __name__ == '__main__':
    main()
