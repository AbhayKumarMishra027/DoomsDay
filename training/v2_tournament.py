"""Development selection and a separate, frozen final V2 tournament."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from submission.policy import PolicyBlend, load_policy
from training.diagnose import trace
from training.tournament import PROFILES, score, summarize
from training.train import WEIGHTS, save
from training.v2_scenarios import scenarios


def evaluate(args):
    seeds = (211,) if args.split=="dev" else (487,809)
    specs = list(scenarios(args.split,args.output.with_suffix(".maps"),5))
    document = dict(split=args.split,seeds=seeds,profiles=PROFILES,models={})
    for candidate in args.candidate:
        label, path = candidate.split("=",1)
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        model = load_policy(checkpoint)
        rows = []
        start = time.perf_counter()
        for task,tier,layout_seed,wad,level,_ in specs:
            ticks = 1600 if task!="public" else 3000 if args.split=="dev" else 4200
            for seed in seeds:
                row = trace(model,checkpoint["temperature"],f"{wad}#{level}",seed,ticks)
                positions = row.pop("trajectory")
                spawn = row["initial_cell"]
                coverage = {(spawn[0]//2,spawn[1]//2)}
                coverage.update((math.floor(r[1]/128),math.floor(r[2]/128))
                                for r in positions[:len(positions)-int(row["exit"])])
                row.update(task=task, tier=tier, layout_seed=layout_seed, tick_cap=ticks,
                           coverage_128=len(coverage), doors_traversed=row["geometry"]["doors_visited"])
                # The official wrapper's clock resets on an exit. Use the observed
                # four-tic decision count only for its small efficiency bonus.
                elapsed = min(ticks,4*row["decisions"]) if row["exit"] else max(0,row["ticks"]-1)
                row["elapsed_tics"] = elapsed
                row["scores"] = {name:score(dict(row,ticks=elapsed),profile,ticks)
                                 for name,profile in PROFILES.items()}
                rows.append(row)
        def metrics(cohort):
            return dict(summarize(cohort),coverage_128=float(np.mean([r["coverage_128"] for r in cohort])))
        groups = defaultdict(list)
        for row in rows:
            groups[row["task"]].append(row)
        document["models"][label] = dict(summary=metrics(rows),tasks={k:metrics(v) for k,v in groups.items()},
             temperature=checkpoint["temperature"],seconds=time.perf_counter()-start,rows=rows)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(document,indent=2)+"\n")
        print(label,json.dumps(document["models"][label]["summary"]),flush=True)


def combine(args):
    if args.output.resolve().is_relative_to(WEIGHTS.parent) or args.output.exists():
        raise ValueError("Must save to a new isolated candidate path")
    release = torch.load(args.release,map_location="cpu",weights_only=True)
    base = load_policy(release)
    trained = [torch.load(path,map_location="cpu",weights_only=True) for path in args.learners]
    architecture = dict(architectures=[*release["architecture"]["architectures"],*(r["architecture"] for r in trained)],
                        weights=[*(w*(1-args.fraction) for w in base.weights),
                                  *(args.fraction/len(trained) for _ in trained)])
    model = PolicyBlend(**architecture)
    for destination,source in zip(model.members,[*base.members,*(load_policy(r) for r in trained)],strict=True):
        destination.load_state_dict(source.state_dict())
    save(args.output,dict(architecture=architecture,model=model.state_dict(),temperature=release["temperature"],
                          update=sum(r["update"] for r in trained)))


def pair_id(row):
    return row["task"],row["wad"],row["map"],row["layout_seed"],row["seed"],row["tick_cap"]


def read_paired_reports(paths, split):
    pool = {}
    for path in paths:
        report = json.loads(path.read_text())
        if (report["split"] != split or set(report["profiles"]) != set(PROFILES)
                or set(report["models"]) & set(pool)):
            raise ValueError(f"Unexpected split, profiles or duplicate model in {path}")
        pool.update(report["models"])
    ids = [pair_id(row) for row in pool["imitation-v1"]["rows"]]
    if len(ids) != len(set(ids)) or any([pair_id(row) for row in model["rows"]] != ids
                                       for model in pool.values()):
        raise ValueError("Reports must have the same ordered, unique episode IDs")
    return pool


def eligibility(model, base):
    anchor, public = base["summary"],base["tasks"]["public"]
    s,p = model["summary"],model["tasks"]["public"]
    gain = min(s["score"][name]-anchor["score"][name] for name in PROFILES)
    public_gain = min(p["score"][name]-public["score"][name] for name in PROFILES)
    progress = ("exit", "keys", "doors_traversed", "unlocks")
    eligible = (gain>0 and public_gain>=-3 and s["survival"]>=anchor["survival"]
                and s["kills"]>=anchor["kills"]-.25 and s["coverage_128"]>=anchor["coverage_128"]*.85
                and sum(s[k] for k in progress)>=sum(anchor[k] for k in progress))
    return dict(eligible=eligible, minimum_profile_gain=gain, minimum_public_profile_gain=public_gain)


def nominate(args):
    pool = read_paired_reports(args.reports, "dev")
    base = pool["imitation-v1"]
    choices = {label:eligibility(model,base) for label,model in pool.items()}
    candidates = [label for label,value in choices.items() if value["eligible"]]
    experiments = [c for c in choices if c not in ("original","imitation-v1")]
    best_experiment = max(experiments,key=lambda label:choices[label]["minimum_profile_gain"])
    selected = max(candidates,key=lambda label:choices[label]["minimum_profile_gain"]) if candidates else "imitation-v1"
    result = dict(selected=selected,best_experiment=best_experiment,development=choices)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


def paired_intervals(candidate, baseline, public_only):
    """Resample layouts jointly, keeping all seeds and both policies together."""
    fields = ("exit", "survival", "kills", "damage", "coverage_128", "doors",
              "doors_traversed", "keys", "unlocks")
    groups = defaultdict(list)
    for a,b in zip(candidate, baseline, strict=True):
        if not public_only or a["task"] == "public":
            groups[(a["wad"],a["map"])].append((a,b))
    sums, weights = [],[]
    for pairs in groups.values():
        sums.append([sum(a[k]-b[k] for a,b in pairs) for k in fields]
                    + [sum(a["tier"]*(a["scores"][k]-b["scores"][k]) for a,b in pairs) for k in PROFILES])
        weights.append([len(pairs)]*len(fields)+[sum(a["tier"] for a,_ in pairs)]*len(PROFILES))
    sums,weights = np.array(sums),np.array(weights)
    picks = np.random.default_rng(2026).integers(len(groups),size=(20_000,len(groups)))
    bounds = np.quantile(sums[picks].sum(1)/weights[picks].sum(1),[.025,.975],axis=0)
    return {k:dict(delta=float(delta), ci95=ci.tolist())
            for k,delta,ci in zip((*fields,*PROFILES),sums.sum(0)/weights.sum(0),bounds.T,strict=True)}


def compare(args):
    pool = read_paired_reports(args.reports, "test")
    label = json.loads(args.nomination.read_text())["selected"]
    base = pool["imitation-v1"]
    result = dict(nominated=label, mixed_suite_gate=eligibility(pool[label],base), paired_vs_imitation={})
    for name,model in pool.items():
        if name != "imitation-v1":
            result["paired_vs_imitation"][name] = {
                scope:paired_intervals(model["rows"],base["rows"],scope=="public")
                for scope in ("mixed","public")}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(label,json.dumps(result["mixed_suite_gate"]),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--split",choices=("dev","final"),required=True)
    e.add_argument("--candidate",action="append",required=True)
    e.add_argument("--output",type=Path,required=True)
    c = sub.add_parser("combine")
    c.add_argument("--release",type=Path,required=True)
    c.add_argument("--learners",type=Path,nargs="+",required=True)
    c.add_argument("--fraction",type=float,required=True)
    c.add_argument("--output",type=Path,required=True)
    n = sub.add_parser("nominate")
    n.add_argument("--reports",type=Path,nargs="+",required=True)
    n.add_argument("--output",type=Path,required=True)
    f = sub.add_parser("compare")
    f.add_argument("--nomination",type=Path,required=True)
    f.add_argument("--reports",type=Path,nargs="+",required=True)
    f.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command=="evaluate":
        args.split = "test" if args.split=="final" else "dev"
        evaluate(args)
    elif args.command=="combine":
        if not 0 < args.fraction < 1:
            parser.error("fraction must be between zero and one")
        combine(args)
    elif args.command=="nominate":
        nominate(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
