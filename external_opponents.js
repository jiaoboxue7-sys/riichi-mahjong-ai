'use strict';
const fs = require('fs');
const path = require('path');
const lines = require('readline').createInterface({input: process.stdin});
const dir = path.join(__dirname, 'external_models/manue');
const compiler = require('./external_models/manue/compiler/coffee-script').CoffeeScript;
require.extensions['.coffee'] = (mod, file) =>
    mod._compile(compiler.compile(fs.readFileSync(file, 'utf8'), {bare:true}), file);
const Game = require('./external_models/manue/coffee/game.coffee');
const Action = require('./external_models/manue/coffee/action.coffee');
const AI = require('./external_models/manue/coffee/manue_ai.coffee');
const Koba = require('./external_models/kobalab/player');
const Core = require('./external_models/kobalab/node_modules/@kobalab/majiang-core');
const agent = new AI(dir);
console.log = () => {}; // Upstream decision diagnostics would corrupt the JSON protocol.
let game, player, dealer, reach, rinshan, lastDiscard, pendingTile;
function tile(p) {
    if (p === '?') return '_';
    const honor = 'ESWNPFC'.indexOf(p);
    return honor >= 0 ? 'z'+(honor+1) : p[1]+(p.endsWith('r')?'0':p[0]);
}
function meld(e) {
    const called = tile(e.pai || e.consumed[0]);
    const digits = e.consumed.map(p=>tile(p)[1]).join('');
    const direction = ['','+','=','-'][(4+e.target-e.actor)%4];
    return Core.Shoupai.valid_mianzi(called[0]+digits+(e.type==='ankan'?'':called[1]+direction));
}
function observeKoba(e,id) {
    const l = (e.actor-dealer+4)%4;
    switch (e.type) {
    case 'start_kyoku':
        dealer=e.oya; reach=null; rinshan=false; pendingTile=null;
        player=new Koba();
        player.kaiju({id,rule:Core.rule(),qijia:(dealer-e.kyoku+5)%4,player:['0','1','2','3']});
        const rotate = arr=>[0,1,2,3].map(i=>arr[(dealer+i)%4]);
        player.qipai({zhuangfeng:'ESWN'.indexOf(e.bakaze),jushu:e.kyoku-1,changbang:e.honba,
            lizhibang:e.kyotaku,defen:rotate(e.scores),baopai:tile(e.dora_marker),
            shoupai:rotate(e.tehais.map((h,i)=>i===id?h.map(tile).join(''):''))});
        break;
    case 'tsumo': player.zimo({l,p:tile(e.pai)},rinshan); rinshan=false; break;
    case 'reach': reach=e.actor; break;
    case 'dahai':
        // A forced discard can bypass choose's multi-action branch after reach.
        if (e.actor === id) pendingTile = null;
        lastDiscard={l,p:tile(e.pai)+(e.tsumogiri?'_':'')+(reach===e.actor?'*':'')};
        player.dapai(lastDiscard); reach=null; break;
    case 'chi': case 'pon': case 'daiminkan':
        player.fulou({l,m:meld(e)}); rinshan=e.type==='daiminkan'; break;
    case 'ankan': player.gang({l,m:meld(e)}); rinshan=true; break;
    case 'kakan': {
        const p=tile(e.pai);
        const pon=player.model.shoupai[l]._fulou.find(m=>m[0]===p[0] && (Number(m[1])||5)===(Number(p[1])||5) && m.length===5);
        player.gang({l,m:pon+p[1]}); rinshan=true; break;
    }
    case 'dora': player.kaigang({baopai:tile(e.dora_marker)}); break;
    }
}
function choose({name,id,events,actions}) {
    for (const e of events) {
        if(name==='kobalab') observeKoba(e,id);
        else {
            if(e.type==='start_game') game=new Game();
            if(!game) throw Error('missing start_game');
            game.updateState(Action.fromPlain(e,game));
            if(e.type==='start_game') agent.initialize(game,game.players()[id]);
        }
    }
    const find = type => actions.findIndex(a=>a.type===type);
    const win=find('hora');
    if(win>=0 || actions.length===1) return win>=0?win:0;
    const calls=actions.filter(a=>['chi','pon','daiminkan'].includes(a.type));
    if(find('dahai')>=0) {
        let pick;
        if(name==='kobalab') {
            const legal = actions.filter(a => a.type === 'dahai').map(a => tile(a.pai));
            const cached = pendingTile && legal.includes(pendingTile.slice(0, 2));
            const result = cached ? pendingTile : player.select_dapai();
            pendingTile=null;
            if(result.endsWith('*') && find('reach')>=0) {pendingTile=result.slice(0,-1);return find('reach');}
            pick=actions.findIndex(a=>a.type==='dahai' && tile(a.pai)===result.slice(0,2));
        } else {
            const legal=actions.filter(a=>a.type==='dahai').map(a=>a.pai);
            const forbidden=agent.player().tehais.filter(p=>!legal.includes(p.toString()));
            const choice=agent.decideDahai(forbidden,agent.player().reachState==='declared',find('reach')>=0);
            if(choice.reach && find('reach')>=0) return find('reach');
            pick=actions.findIndex(a=>a.type==='dahai' && a.pai===choice.dahai.toString());
        }
        if(pick<0) throw Error('illegal discard');
        return pick;
    }
    if(calls.length) {
        if(name==='kobalab') {
            const result=player.select_fulou(lastDiscard);
            const pick=calls.find(a=>meld(a)===result);
            if(pick) return actions.indexOf(pick);
        } else {
            const options=calls.filter(a=>a.type!=='daiminkan');
            if(options.length) {
                const result=agent.decideFuro(options.map(a=>Action.fromPlain(a,game))).toPlain();
                const pick=options.find(a=>a.type===result.type && a.consumed.slice().sort().join()===result.consumed.slice().sort().join());
                if(pick) return actions.indexOf(pick);
            }
        }
    }
    return find('none');
}
lines.on('line', line=>{
    try { process.stdout.write(JSON.stringify({index:choose(JSON.parse(line))})+'\n'); }
    catch(e) { process.stdout.write(JSON.stringify({error:e.stack})+'\n'); }
});
