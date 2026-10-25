"""Observable-only fixed styles for independent evaluation, not training teachers."""
from env_adapter import RED_TILES
from match_agents import BaselineAgent
from riichienv import calculate_shanten


class CautiousAgent(BaselineAgent):
    def choose(self,v):
        wins=[i for i,c in enumerate(v.candidates) if c.kind in ('ron','tsumo')]
        if wins:return wins[0]
        disc=[i for i,c in enumerate(v.candidates) if c.kind=='discard']
        threats=[p for p in range(4) if p!=v.player_id and v.riichi_declared[p]]
        if disc and threats and not v.riichi_declared[v.player_id]:
            minimum=min(calculate_shanten([t for t in v.hand if t!=v.candidates[i].tile]) for i in disc)
            safe=[i for i in disc if all(v.candidates[i].tile//4 in {t//4 for t in v.discards[p]} for p in threats)]
            if minimum>=1 and safe:return self.choose_discard(v,safe)
        # React defensively to any riichi; otherwise use the speed baseline.
        if threats:
            passes=[i for i,c in enumerate(v.candidates) if c.kind=='pass']
            if passes:return passes[0]
        return super().choose(v)


class CallingAgent(BaselineAgent):
    def choose(self,v):
        wins=[i for i,c in enumerate(v.candidates) if c.kind in ('ron','tsumo')]
        if wins:return wins[0]
        if any(c.kind in ('discard','riichi') for c in v.candidates):return super().choose(v)
        current=calculate_shanten(list(v.hand))
        calls=[]
        value_honors={31,32,33,27+v.round_wind,27+(v.player_id-v.oya)%4}
        secured=any(len(m)>=3 and len({t//4 for t in m})==1 and m[0]//4 in value_honors for m in v.melds[v.player_id])
        for i,c in enumerate(v.candidates):
            if c.kind not in ('chi','pon'):continue
            after=list(v.hand)
            for t in c.consume_tiles:after.remove(t)
            full=[*after,*c.consume_tiles,c.tile,*[t for m in v.melds[v.player_id] for t in m]]
            tanyao=all(t//4<27 and t//4%9 not in (0,8) for t in full)
            honor=c.kind=='pon' and c.tile//4 in value_honors
            if not (secured or tanyao or honor):continue
            best=min(calculate_shanten(after[:j]+after[j+1:]) for j in range(len(after)))
            if best<current:calls.append((best,i))
        if calls:return min(calls)[1]
        return super().choose(v)
