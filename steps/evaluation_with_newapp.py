import json
import os.path
from logging import exception
from pathlib import Path

from numpy.f2py.auxfuncs import throw_error

from helpers import *
import pandas as pd
import argparse
if __name__=="__main__":
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="evaluate",
        description="Evaluate the API responses."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    args = parser.parse_args()


    responses_dir=get_responses_dir(args.exp_name,clear=False)
    results_dir=get_results_dir(args.exp_name)
    inst_dir=get_instances_dir(args.exp_name)


    _model_cost_per_1m_tokens = {
            # https://openai.com/api/pricing/
            "gpt-3.5-turbo": {"prompt": 0.5, "completion": 1.5},
            "gpt-3.5-turbo-0125": {"prompt": 0.5, "completion": 1.5},
            "gpt-3.5-turbo-instruct": {"prompt": 1.5, "completion": 2.0},
            "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
            "gpt-4o": {"prompt": 5, "completion": 15},
            "gpt-4o-2024-05-13": {"prompt": 5, "completion": 15},
            "gpt-4-turbo": {"prompt": 10, "completion": 30},
            "gpt-4-turbo-2024-04-09": {"prompt": 10, "completion": 30},
            "gpt-4": {"prompt": 30, "completion": 60},
            # https://platform.openai.com/docs/deprecations/
            "gpt-3.5-turbo-0301": {"prompt": 1.5, "completion": 2.0},
            "gpt-3.5-turbo-0613": {"prompt": 1.5, "completion": 2.0},
            "gpt-3.5-turbo-16k-0613": {"prompt": 3, "completion": 4.0},
            "gpt-3.5-turbo-1106": {"prompt": 1.0, "completion": 2.0},
            "gpt-5-mini":{"prompt": 0.25,"cached":0.025, "completion": 2.0},
        }
    truth_list=[]
    for inst in list(sorted(inst_dir.glob("*"))):
        df=pd.read_csv(inst.joinpath(f"table.csv"))
        res=df.query(f"label == {True}")
        try:
            truth=int(res["id_right"].values[0])
        except:
            truth=None
        truth_list.append((int(inst.name),truth))
    compare_results=[]
    match_results=[]
    sixshot_match_results=[]
    select_results=[]
    tournament_results=[]
    empty_count=0
    select_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    match_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    sixshot_match_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    compare_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    tournament_stats={"true_positives":0,"false_positives":0,"false_negatives":0,"true_negatives":0,"total_prompt_tokens":0,"total_completion_tokens":0}
    for response in list(sorted(responses_dir.glob("*.json"))):
        with open(response, "r", encoding="utf-8") as file:
            if os.path.getsize(response)>0:
                res=json.load(file)
                if res.__contains__("error"):
                    empty_count+=1
                    continue
                try:
                    content=res["choices"][0]["message"]["content"]
                except:
                    empty_count+=1
                    continue
                if content is None:
                    empty_count+=1
                    continue

                final_answer = None

                # Attempt 1: Try parsing as JSON (for the {"answer": "No"} format)
                try:
                    parsed_inner = json.loads(content)
                    if isinstance(parsed_inner, dict) and "answer" in parsed_inner:
                        final_answer = parsed_inner["answer"]
                        if final_answer is None:
                            final_answer='null'
                except (json.JSONDecodeError, TypeError):
                    pass

                if final_answer is None:
                    if ";" in content:
                        final_answer=content

                if final_answer is None and final_answer!='null':
                    print(response.name,content)
                    empty_count+=1
                    continue
                # if "answer" in content:
                #     content=json.loads(content)["answer"]
                #
                # # content= content if content in ['Yes','No','A','B'] or ";" in content else (int(content) if content is not None and content != 'null' and content != '' else None)
                # if content is not None and ";" in content:
                #     print("found")
            else:
                empty_count+=1
                continue
            content=final_answer
            # print(type(content),content)
            # json.loads(content)
            prompt_tokens=res["usage"]["prompt_tokens"]
            completion_tokens=res["usage"]["completion_tokens"]

            res_content={"content":content,"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens}
        split_name=response.name.replace(".json","").split("_")
        left_id=int(split_name[0])
        if response.name.__contains__("select"):
            select_results.append((left_id,int(content) if content!='null' else None,prompt_tokens,completion_tokens))
        elif response.name.__contains__("sixshotmatch"):
            right_id = int(split_name[2])
            sixshot_match_results.append(
                (left_id, right_id, True if content == "Yes" else False, prompt_tokens, completion_tokens))
        elif response.name.__contains__("cmpmatch"):
            # split_compare=split_name[1].split("-")
            cmp_id=int(split_name[2])
            compare_results.append((left_id,cmp_id,True if content=="Yes" else False,prompt_tokens,completion_tokens))
        elif response.name.__contains__("match"):
            right_id=int(split_name[2])
            match_results.append((left_id,right_id,True if content=="Yes" else False,prompt_tokens,completion_tokens))
        elif response.name.__contains__("compare"):
            compare_stats["total_prompt_tokens"]+=prompt_tokens
            compare_stats["total_completion_tokens"]+=completion_tokens
        elif response.name.__contains__("tournament"):
            left_id=int(split_name[0])
            right_id=content.split(":")[-1].split(";")
            match_res=right_id[1]
            right_id=right_id[0]
            try:
                tournament_results.append((left_id,int(right_id),True if match_res=="Yes" else False,prompt_tokens,completion_tokens))
            except:
                empty_count+=1
                continue


    #select
    for res in select_results:
        left_id=res[0]
        truth=None
        select_stats["total_prompt_tokens"]+=res[2]
        select_stats["total_completion_tokens"]+=res[3]
        inst_res=pd.read_csv(inst_dir.joinpath(f"{left_id}/table.csv"))
        for _,r in inst_res.iterrows():
            if r['id_right']==res[1]:
                if r['label']:
                    select_stats["true_positives"]+=1
                else:
                    select_stats["false_positives"]+=1
            else:
                if r['label']:
                    select_stats["false_negatives"]+=1
                else:
                    select_stats["true_negatives"]+=1

        # for t in truth_list:
        #     if t[0]==left_id:
        #         truth=t[1]
        # if res[1] == truth:
        #     select_stats["true_positives"] += 1
        # elif res[1] is not None and res[1] != truth:
        #     select_stats["false_positives"] += 1
        # elif res[1] is None and truth is not None:
        #     select_stats["false_negatives"] += 1
        # else:
        #     select_stats["true_negatives"] += 1

    for res in match_results:
        # print()
        left_id=res[0]
        truth=None
        match_stats["total_prompt_tokens"]+=res[3]
        match_stats["total_completion_tokens"]+=res[4]
        inst_res=pd.read_csv(inst_dir.joinpath(f"{left_id}/table.csv"))
        act=inst_res.query(f"id_right=={res[1]}").to_dict('records')[0]
        # print(act)
        match_stats["true_positives"]+=int(res[2] and act['label'])
        match_stats["false_positives"]+=int(res[2] and not act['label'])
        match_stats["true_negatives"]+=int(not res[2] and not act['label'])
        match_stats["false_negatives"]+= int(not res[2] and act['label'])
        # for t in truth_list:
        #     if t[0]==left_id:
        #         truth=t[1]
        # result=int(res[1])
        # if result==truth and res[2]:
        #     match_stats["true_positives"]+=1
        # elif result!=truth and res[2]:
        #     match_stats["false_positives"]+=1
        # elif result==truth and not res[2]:
        #     match_stats["false_negatives"]+=1
        # else:
        #     match_stats["true_negatives"]+=1

    for res in sixshot_match_results:
        left_id=res[0]
        truth=None
        sixshot_match_stats["total_prompt_tokens"]+=res[3]
        sixshot_match_stats["total_completion_tokens"]+=res[4]

        inst_res = pd.read_csv(inst_dir.joinpath(f"{left_id}/table.csv"))
        act = inst_res.query(f"id_right=={res[1]}").to_dict('records')[0]
        sixshot_match_stats["true_positives"] += int(res[2] and act['label'])
        sixshot_match_stats["false_positives"] += int(res[2] and not act['label'])
        sixshot_match_stats["true_negatives"] += int(not res[2] and not act['label'])
        sixshot_match_stats["false_negatives"] += int(not res[2] and act['label'])



    for res in compare_results:
        left_id=res[0]
        result=int(res[1])
        truth=None
        compare_stats["total_prompt_tokens"]+=res[3]
        compare_stats["total_completion_tokens"]+=res[4]
        for t in truth_list:
            if t[0]==left_id:
                truth=t[1]
                break
        # result=int(res[3]) if res[3] is not None else None
        res_inst=pd.read_csv(inst_dir.joinpath(f"{left_id}/table.csv"))
        for _,r in res_inst.iterrows():
            if r['id_right']==result:
                if res[2]:
                    if r['label']:
                        compare_stats["true_positives"]+=1
                    else:
                        compare_stats["false_positives"]+=1
                else:
                    if r['label']:
                        compare_stats["false_negatives"]+=1
                    else:
                        compare_stats["true_negatives"]+=1
            else:
                if r['label']:
                    compare_stats["false_negatives"]+=1
                else:
                    compare_stats["true_negatives"]+=1

    for res in tournament_results:
        left_id=res[0]
        result=res[1]
        tournament_stats["total_prompt_tokens"]+=res[3]
        tournament_stats["total_completion_tokens"]+=res[4]

        res_inst = pd.read_csv(inst_dir.joinpath(f"{left_id}/table.csv"))
        # print(f"{left_id}:{result}:{res[2]}")
        for _, r in res_inst.iterrows():
            if r['id_right'] == result:
                if res[2]:
                    if r['label']:
                        tournament_stats["true_positives"] += 1
                    else:
                        tournament_stats["false_positives"] += 1
                else:
                    if r['label']:
                        tournament_stats["false_negatives"] += 1
                    else:
                        tournament_stats["true_negatives"] += 1
            else:
                if r['label']:
                    tournament_stats["false_negatives"] += 1
                else:
                    tournament_stats["true_negatives"] += 1

    def calculate_f1(stats):
        return (2*stats["true_positives"])/((2*stats["true_positives"])+stats["false_positives"]+stats["false_negatives"])

    def calculate_cost(stats):
        return ((stats["total_prompt_tokens"]/1000000)*_model_cost_per_1m_tokens["gpt-5-mini"]["prompt"])+((stats["total_completion_tokens"]/1000000)*_model_cost_per_1m_tokens["gpt-5-mini"]["completion"])

    print(f"selection:\n F1:{calculate_f1(select_stats)}\n Cost:{calculate_cost(select_stats)}$")
    print(select_stats)
    print(f"matching:\n F1:{calculate_f1(match_stats)}\n Cost:{calculate_cost(match_stats)}$")
    print(match_stats)
    print(f"six_shot-matching:\n F1:{calculate_f1(sixshot_match_stats)}\n Cost:{calculate_cost(sixshot_match_stats)}$")
    print(sixshot_match_stats)
    print(f"comparing:\n F1:{calculate_f1(compare_stats)}\n Cost:{calculate_cost(compare_stats)}$")
    print(compare_stats)
    print(f"tournament:\n F1:{calculate_f1(tournament_stats)}\n Cost:{calculate_cost(tournament_stats)}$")
    print(tournament_stats)
    print(f"empty responses:{empty_count}")
    results={
            "selection":{
            "f1_score":calculate_f1(select_stats),
            "cost":calculate_cost(select_stats),
        },
        "matching": {
            "f1_score": calculate_f1(match_stats),
            "cost": calculate_cost(match_stats),
        },
        "six_shot-matching": {
            "f1_score": calculate_f1(sixshot_match_stats),
            "cost": calculate_cost(sixshot_match_stats),
        },
        "comparing": {
            "f1_score": calculate_f1(compare_stats),
            "cost": calculate_cost(compare_stats),
        },
        "tournament":{
            "f1_score": calculate_f1(tournament_stats),
            "cost": calculate_cost(tournament_stats),
        }
    }

    with open(results_dir / "results_modified_app.json", "w", encoding="utf-8") as file:
        json.dump(results, file,indent=4)

