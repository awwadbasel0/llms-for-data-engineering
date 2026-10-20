import argparse
import dataclasses
import json
import logging
import threading
import time
from pathlib import Path
import pandas as pd
import tqdm
import os
from helpers import get_instances_dir, get_requests_dir,BM25_Retriever,prepare_example_messages

logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logging.basicConfig(format="[%(asctime)s][%(levelname)s] %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="prepare_requests",
        description="Prepare the API requests."
    )
    parser.add_argument(
        "exp_name",
        help="name of the experiment"
    )
    parser.add_argument(
        "example_file",
        help="where to get examples from, must be in ./data/download/tables/remains"
    )
    parser.add_argument(
        "-t", "--max_completion_tokens",
        required=True,
        type=int,
        help="maximum number of tokens to generate"
    )
    parser.add_argument(
        "-r", "--reasoning_effort",
        required=True,
        type=str,
        help="reasoning effort (minimal, low, medium, high)"
    )
    args = parser.parse_args()

    instances_dir = get_instances_dir(args.exp_name)
    requests_dir = get_requests_dir(args.exp_name, clear=True)

    # with open(instances_dir / "all_column_types.json", "r", encoding="utf-8") as file:
    #     all_column_types = json.load(file)
    instance_paths = list(sorted(instances_dir.glob("*/")))
    context={"running":0}
    # lock=threading.Lock()
    df=pd.read_csv(Path("./data/download/tables/remains").joinpath(args.example_file+".csv"))
    retriever=BM25_Retriever(df)
    threads=[]
    with tqdm.tqdm(instance_paths,desc=f"{args.exp_name} - prepare requests") as pbar:
        for inst_path in pbar:
            while True:
                if context["running"]<5:
                    context["running"]+=1
                    def execute(instance_path, pb,context):
                        df = pd.read_csv(instance_path / "table.csv")
                        records=[]
                        matching_requests = []
                        sixshot_matching_requests = []
                        compare_requests = []
                        left_record=df['record_left'][0]
                        for _,record in df.iterrows():
                            # print(f"record:{record[]}")
                            right_id=record["id_right"]
                            right_record=record['record_right']
                            records.append(f'id:{right_id},record:{right_record}')

                            #matching
                            #normal
                            #\nonly include the answer in response, don't give reasoning."Output in JSON format: \"{\\\"reasoning\\\": \\\"...\\\", \\\"answer\\\": \\\"...\\\"}\""
                            match_message=("Do these two records refer to the same real-world entity?"
                                           " Answer Yes if they do, No if they do not, don't include reasoning.\n"+ "Output in JSON format: \"{\\\"answer\\\": \\\"...\\\"}\""
                                           f"Record(1): {left_record}\n"
                                           f"Record(2): {right_record}")
                            matching_requests.append((right_id,{
                                "messages": [
                                    {
                                        "role": "user",
                                        "content":match_message
                                    }
                                ],
                                "model": "gpt-5-mini-2025-08-07",
                                "max_completion_tokens": args.max_completion_tokens,
                                "reasoning_effort": args.reasoning_effort
                            }))
                            # 6 shot
                            cutoff=3
                            examples=retriever.query(f"{right_record} {left_record}",cutoff)
                            example_messages=prepare_example_messages(examples)
                            example_messages.append({
                                        "role": "user",
                                        "content":match_message
                                    })
                            sixshot_matching_requests.append((right_id,{
                                "messages": example_messages,
                                "model": "gpt-5-mini-2025-08-07",
                                "max_completion_tokens": args.max_completion_tokens,
                                "reasoning_effort": args.reasoning_effort
                            }))
                            #comparing
                            # compare_df=df.query(f"id_right!={right_id}")
                            # for _,recordComp in compare_df.iterrows():
                            #     recordcmp_id = recordComp["id_right"]
                            #     exists_dupe=False
                            #     for rec  in compare_requests:
                            #         if rec[0]==recordcmp_id and rec[1]==right_id:
                            #             exists_dupe=True
                            #             break
                            #     if exists_dupe:
                            #         continue
                            #     #\nonly include the answer in response, don't give reasoning.
                            #     recordcmp=recordComp["record_right"]
                            #     # compare_message=(f"Which of the following two records is more likely to refer to the same real-world entity as the given record? Answer with the corresponding record identifier {right_id} or {recordcmp_id} or null if neither match.\n "+ "Output in JSON format: \"{\\\"reasoning\\\": \\\"...\\\", \\\"answer\\\": \\\"...\\\"}\""
                            #     sep="{"
                            #     compare_message=(f"Which of the following two records is more likely to refer to the same real-world entity as the given record? Answer with the corresponding record identifier {sep}{right_id}{sep} or {sep}{recordcmp_id}{sep}\n "+ "Output in JSON format: \"{\\\"reasoning\\\": \\\"...\\\", \\\"answer\\\": \\\"...\\\"}\""
                            #                      f"Given record:\n{left_record}\n"
                            #                      f"{right_id} Record:\n {right_record}\n"
                            #                      f"{recordcmp_id} Record:\n {recordcmp}")
                            #     compare_requests.append((right_id,recordcmp_id,{
                            #         "messages": [
                            #             {
                            #                 "role": "user",
                            #                 "content":compare_message
                            #             }
                            #         ],
                            #         "model": "gpt-5-mini-2025-08-07",
                            #         "max_completion_tokens": int(args.max_completion_tokens/2),
                            #         "reasoning_effort": "low"
                            #     }))
                        #selecting
                        str_records='\n'.join(records)
                        select_message=(f"Select a record from the following candidates that refers to the same real-world entity as the given record.:\n{left_record}?\n"
                                        f"Answer with the corresponding record ID or null if no record matches, don't include reasoning.\n"+ "Output in JSON format: \"{\\\"answer\\\": \\\"...\\\"}\""
                                        f"record list:\n{str_records}"
                                        )
                        #\nonly include the answer in response, don't give reasoning.


                        request_select = {
                            "messages": [
                                {
                                    "role": "user",
                                    "content":select_message
                                }
                            ],
                            "model": "gpt-5-mini-2025-08-07",
                            "max_completion_tokens": args.max_completion_tokens,
                            "reasoning_effort": args.reasoning_effort
                        }


                        request_path = requests_dir / f"{instance_path.name}_select.json"
                        with open(request_path, "w", encoding="utf-8") as file:
                            json.dump(request_select, file,indent=4)

                        for (right_id, request) in matching_requests:
                            request_path = requests_dir / f"{instance_path.name}_match_{right_id}.json"
                            with open(request_path, "w", encoding="utf-8") as file:
                                json.dump(request, file, indent=4)

                        for (right_id, request) in sixshot_matching_requests:
                            request_path = requests_dir / f"{instance_path.name}_sixshotmatch_{right_id}.json"
                            with open(request_path, "w", encoding="utf-8") as file:
                                json.dump(request, file, indent=4)

                        for (right_id,cmp_id,request) in compare_requests:
                            request_path = requests_dir / f"{instance_path.name}_{right_id}-compare-{cmp_id}.json"
                            with open(request_path, "w", encoding="utf-8") as file:
                                json.dump(request, file,indent=4)

                        context["running"]-=1


                    threads.append(threading.Thread(target=execute,args=(inst_path,pbar,context)))
                    threads[-1].start()
                    break
                time.sleep(0.1)

        for thread in threads:
            if thread is not None:
                thread.join()

