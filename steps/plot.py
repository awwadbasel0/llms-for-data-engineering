import argparse
import json
import logging
import pandas as pd
from matplotlib import pyplot as plt
from operator import add
from helpers import get_results_dir, get_data_dir

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="plot",
        description="Draw plots from multiple experiments."
    )
    parser.add_argument(
        "experiments",
        metavar="EXPERIMENTS",
        nargs="+",
        type=str,
        help="List of experiments to plot and compare."
    )
    args = parser.parse_args()

    ####################################################################################################################
    # accuracy for different numbers of rows
    ####################################################################################################################

    data_dir=get_data_dir()
    result_dirs=[get_results_dir(experiment) for experiment in args.experiments]
    results=[]

    for result_dir in result_dirs:
        with open(result_dir / "results_modified_app.json", "r", encoding="utf-8") as file:
            results.append(json.load(file))

    select=([result["selection"]["f1_score"]*100 for result in results])
    select_f1=select.copy()
    select_cost=([result["selection"]["cost"] for result in results])
    select.append(sum(select)/len(select))
    select.append(sum(select_cost)/(len(select)-1))

    match=([result["matching"]["f1_score"]*100 for result in results])
    match_f1=match.copy()
    match_cost=([result["matching"]["cost"] for result in results])
    match.append(sum(match)/len(match))
    match.append(sum(match_cost)/(len(match)-1))

    six_shot=([result["six_shot-matching"]["f1_score"]*100 for result in results])
    six_f1=six_shot.copy()
    six_cost=([result["six_shot-matching"]["cost"] for result in results])
    six_shot.append(sum(six_shot)/len(six_shot))
    six_shot.append(sum(six_cost)/(len(six_shot)-1))

    compare=([result["comparing"]["f1_score"]*100 for result in results])
    compare_f1=compare.copy()
    compare_cost=([result["comparing"]["cost"] for result in results])
    compare.append(sum(compare)/len(compare))
    compare.append(sum(compare_cost)/(len(compare)-1))

    tournament = ([result["tournament"]["f1_score"]*100 for result in results])
    tournament_f1=tournament.copy()
    tournament_cost = ([result["tournament"]["cost"] for result in results])
    tournament.append(sum(tournament) / len(tournament))
    tournament.append(sum(tournament_cost) / (len(tournament) - 1))

    datasets=[experiment for experiment in args.experiments]
    datasets.append("mean")
    datasets.append("cost mean")
    df=pd.DataFrame({"GPT-5-mini":datasets,"matching":match,"six_shot":six_shot,"comparing":compare,"selection":select,"tournament":tournament})
    df=df.transpose()
    df.to_csv(data_dir/"experiments"/"plot.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.plot(args.experiments, compare_cost, label="Comparing approach")
ax1.plot(args.experiments, tournament_cost, label="Tournament approach")
ax1.plot(args.experiments, select_cost, label="Select approach")
ax1.plot(args.experiments, six_cost, label="Six shot matching approach")
ax1.plot(args.experiments, match_cost, label="Matching approach")

ax1.set_title("Comparing different approach costs")
ax1.set_xlabel("Experiment")
ax1.set_ylabel("Cost in dollars for 400 instances")

ax2.plot(args.experiments, compare_f1)
ax2.plot(args.experiments, tournament_f1)
ax2.plot(args.experiments, select_f1)
ax2.plot(args.experiments, six_f1)
ax2.plot(args.experiments, match_f1)
ax2.set_title("Comparing different approach f1")
ax2.set_xlabel("Experiment")
ax2.set_ylabel("f1 score for 400 instances")

plt.subplots_adjust(wspace=0.65,top=0.95)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.5, 0.9), fancybox=True, shadow=True)

plt.savefig(data_dir/"experiments"/"compare-vs-tournament.png", bbox_inches='tight')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.plot(args.experiments, compare_cost, label="Comparing approach", linestyle='--', marker='+', markersize=10)
ax1.plot(args.experiments, tournament_cost, label="Tournament approach", linestyle='--', marker='+', markersize=10)
ax1.plot(args.experiments, select_cost, label="Select approach", linestyle='--', marker='+', markersize=10)
ax1.plot(args.experiments, six_cost, label="Six shot matching approach", linestyle='--', marker='+', markersize=10)
ax1.plot(args.experiments, match_cost, label="Matching approach", linestyle='--', marker='+', markersize=10)

ax1.set_title("Comparing different approach costs", fontsize=18)
ax1.set_xlabel("Experiment", fontsize=16)
ax1.set_ylabel("Cost in dollars for 400 instances", fontsize=16)
ax1.tick_params(axis='both', labelsize=14)

ax2.plot(args.experiments, compare_f1, linestyle='--', marker='+', markersize=10)
ax2.plot(args.experiments, tournament_f1, linestyle='--', marker='+', markersize=10)
ax2.plot(args.experiments, select_f1, linestyle='--', marker='+', markersize=10)
ax2.plot(args.experiments, six_f1, linestyle='--', marker='+', markersize=10)
ax2.plot(args.experiments, match_f1, linestyle='--', marker='+', markersize=10)

ax2.set_title("Comparing different approach f1", fontsize=18)
ax2.set_xlabel("Experiment", fontsize=16)
ax2.set_ylabel("f1 score for 400 instances", fontsize=16)
ax2.tick_params(axis='both', labelsize=14)

plt.subplots_adjust(wspace=1.2, top=1.2)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.5, 1.05), fancybox=True, shadow=True, fontsize=15)

plt.savefig(data_dir/"experiments"/"compare-vs-tournament.png", bbox_inches='tight')

plt.plot(["Matching","6 Shot","Selecting","Comparing"])