"""Post-hoc competition sensitivity using immutable per-episode components."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("imitation_v1", "dagger_r2", "dagger")
TIERS = dict(equal=[1,1,1,1], linear=[1,2,3,4], steep=[1,2,4,8], gauntlet=[1,2,4,16])
PROFILES = dict(balanced=[1,1,1,1], exit_heavy=[2,1,1,1],
                progression_heavy=[1,2,1,1], combat_heavy=[1,1,2,1])
PUBLIC_FRACTIONS = (0, .25, .50, .75, 1)
PAIR_NAMES = ("r2_minus_v1", "final_minus_v1", "final_minus_r2")
BOOTSTRAPS = 30_000


def weights(row):
    return [
        row["exit_bonus"],
        sum(row[f] for f in ("keys_points","doors_points","locked_doors_points")),
        row["kill_points"] + row["health_loss_penalty"] + row["death_penalty"],
        row["area_points"],
    ]


def clusters(data):
    order = None
    groups = {}
    for i,model in enumerate(MODELS):
        rows = [(r,weights(r)) for r in data["raw"][model]["episodes"]
                if r["suite"] in ("untouched-public","procedural")]
        ids = [(r["suite"],r["tier"],r["layout"],r["seed"],r["tick_cap"]) for r,_ in rows]
        if order is None:
            order = ids
        assert ids == order and len(ids) == len(set(ids)) == 48
        for (r,vector),(suite,tier,level,seed,_) in zip(rows,ids,strict=True):
            assert abs(sum(vector)-r["score"]) < 1e-9
            groups.setdefault((suite,tier),{}).setdefault(level,{}).setdefault(seed,[None]*len(MODELS))[i]=vector
    ordered = [groups["procedural",i] for i in range(1,5)] + [groups["untouched-public",None]]
    assert [len(a) for a in ordered] == [3,3,3,3,12]
    rng=np.random.default_rng(3011503)
    means, samples = [],[]
    for group in ordered:
        assert all(len(d)==2 for d in group.values())
        x=np.array([list(d.values()) for d in group.values()],dtype=float).mean(axis=1)
        assert x.shape[1:] == (3,4)
        ix=rng.integers(len(x),size=(BOOTSTRAPS,len(x)))
        means.append(x.mean(axis=0))
        samples.append(x[ix].mean(axis=1))
    return np.array(means),np.array(samples)


def scenarios(means,samples):
    for option, tier_w in TIERS.items():
        for profile, reward_w in PROFILES.items():
            for public in PUBLIC_FRACTIONS:
                mix=np.array([*(np.array(tier_w)/sum(tier_w)*(1-public)),public])
                point=np.einsum("t,tmc,c->m",mix,means,reward_w)
                draws=np.einsum("t,tbmc,c->bm",mix,samples,reward_w)
                delta=np.stack((draws[:,1]-draws[:,0],draws[:,2]-draws[:,0],draws[:,2]-draws[:,1]),axis=1)
                low,high=np.quantile(delta,[.025,.975],axis=0)
                gains=[point[1]-point[0],point[2]-point[0],point[2]-point[1]]
                row=dict(tier_mix=option, profile=profile, public_like=public,
                         **dict(zip(MODELS,map(float,point),strict=True)), winner=MODELS[int(np.argmax(point))])
                for key,d,lo,hi in zip(PAIR_NAMES,gains,low,high,strict=True):
                    row.update({key:float(d),f"{key}_lo":float(lo),f"{key}_hi":float(hi)})
                yield row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.evidence.read_text(encoding="utf-8"))
    assert data["selection"]["selected"] == "imitation_v1"
    means, draws=clusters(data)
    rows=list(scenarios(means,draws))
    with (args.directory/"SCENARIOS.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    central=next(r for r in rows if (r["tier_mix"],r["profile"],r["public_like"])==("linear","balanced",.25))
    # Pure public rows have no tier assumption and would otherwise be replicated four times.
    unique=[r for r in rows if r["public_like"]!=1 or r["tier_mix"]=="linear"]
    official_like=[r for r in unique if r["tier_mix"] in ("linear","steep","gauntlet") and r["public_like"] in (0,.25,.5)]
    stats=dict(
        frozen=data["selection"],central=central,scenarios=rows,
        full_wins={m:sum(r["winner"]==m for r in unique) for m in MODELS},
        hard_weighted_wins={m:sum(r["winner"]==m for r in official_like) for m in MODELS},
        profiles=PROFILES,tier_mixes=TIERS,public_like_fractions=PUBLIC_FRACTIONS,
        tier_order=["tier1","tier2","tier3","tier4","untouched_public"],
        mean_component_vectors=means.tolist(),checks=data["selection"]["checks"],
        excluded_diagnostics=["MAP01-MAP10","MAP17-MAP20"],
    )
    (args.directory/"sensitivity.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:stats[k] for k in ("central","full_wins","hard_weighted_wins")},indent=2))
    print("No incumbent win:", all(row["winner"]!="imitation_v1" for row in rows))


if __name__=="__main__":
    main()
