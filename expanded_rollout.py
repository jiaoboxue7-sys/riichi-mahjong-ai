from train_v6_round_reward import (MatchAdapter, MortalBridge, ENGINE_VERSION, RULE_FLAGS, encode_public, torch, dist_for, match_result, RANK_REWARD, boundary_rewards, atomic_json, replay_match)

def rollout(model, device, seed, seat, names, frozen, trace_path, rank_model):
    game = MatchAdapter(seed)
    agents = {p: MortalBridge(p) if name == 'mortal' else frozen[name] for p, name in names.items()}
    for name in names.values():
        if name in ("kobalab", "manue"):
            frozen[name].reset()
    record = dict(format_version=1, engine=f'riichienv=={ENGINE_VERSION}', mode='4p-red-half',
                  rule_flags=RULE_FLAGS, seed=seed, actions=[], completed=False,
                  learner_seat=seat, opponents=names, learner_decisions=[])
    trajectory = []
    decision_rounds = []
    starts = []
    log_cursor = 0
    while not game.env.done():
        if game.steps >= 20000: raise RuntimeError('Incomplete game: step limit')
        events = game.env.mjai_log
        starts.extend(e for e in events[log_cursor:] if e['type'] == 'start_kyoku')
        log_cursor = len(events)
        if not starts:
            raise RuntimeError('Decision before first round')
        views = game.views(); choices = {}
        for pid, view in views.items():
            if pid != seat:
                choices[pid] = agents[pid].choose(view, game.env.mjai_log) if names[pid] in ('mortal', 'kobalab', 'manue') else agents[pid].choose(view)
                continue
            encoded = encode_public(view)
            if len(encoded.indices) == 1:
                action_index = 0
                old_logp = 0.0
            else:
                with torch.inference_mode():
                    dist = dist_for(model, [encoded], device)
                    action = dist.sample(); action_index = int(action.item())
                    old_logp = float(dist.log_prob(action).item())
                decision_rounds.append(len(starts)-1)
                trajectory.append((encoded, action_index, old_logp))
            choices[pid] = encoded.indices[action_index]
            record['learner_decisions'].append(dict(step=game.steps, candidate_count=len(encoded.indices),
                selected_index=action_index, log_probability=old_logp,
                action_key=view.candidates[choices[pid]].key()))
        record['actions'].append({str(p): views[p].candidates[index].key() for p, index in choices.items()})
        game.step(choices)
    result = match_result(game)
    record.update(result=result, completed=True, mjai_events=game.env.mjai_log)
    terminal = RANK_REWARD[result['ranks'][seat] - 1]
    if len(starts) != result['rounds']:
        raise RuntimeError('Missing round boundaries')
    estimates, ends, deltas = boundary_rewards(rank_model, starts, seat, terminal)
    record.update(round_expected_reward=estimates, round_reward=deltas)
    atomic_json(trace_path, record)
    if replay_match(trace_path) != result: raise RuntimeError('Replay verification failed')
    return trajectory, result, terminal, [ends[i] for i in decision_rounds]


