#!/usr/bin/bash
set -e

STATE_FILE="completed_steps.txt"

if [ ! -f "$STATE_FILE" ]; then echo "" > "$STATE_FILE"; fi

# this stores id's of already completed steps of processing in completed_steps.txt so you don't have to redo them
# to force a redo of a step delete the id of the step from the txt file
run_step() {
    local step_id=$1
    shift

    local step_completed=false
    while IFS= read -r line; do
        line="${line%$'\r'}"

        if [ "$line" = "$step_id" ]; then
            step_completed=true
            break
        fi
    done < "$STATE_FILE"

    if [ "$step_completed" = true ]; then
        echo "Skipping $step_id: Already completed."
    else
        echo "Running $step_id..."
        "$@"

        echo "$step_id" >> "$STATE_FILE"
        echo "Completed $step_id."
    fi
}

DATASETS=(
    "AG amazon-google"
    "DA dblp-acm"
    "DS dblp-scholar"
    "ITM imdb-tmdb"
    "ITV imdb-tvdb"
    "TTV tmdb-tvdb"
    "WA walmart-amazon"
)

run_step "download" venv/bin/python ./steps/download.py

for dataset in "${DATASETS[@]}"; do
    read -r SHORT_CODE LONG_NAME <<< "$dataset"

    echo "processing Dataset: $SHORT_CODE"

    run_step "init_${SHORT_CODE}" venv/bin/python ./steps/preprocess.py "$SHORT_CODE" "$LONG_NAME" -n 400
    run_step "prep_${SHORT_CODE}" venv/bin/python ./steps/prepare_requests.py "$SHORT_CODE" "$LONG_NAME" -t 1000 -r medium
    run_step "comp_${SHORT_CODE}" venv/bin/python ./steps/prepare_comparisons_bubble.py "$SHORT_CODE" -t 1000 -r medium
    run_step "appr_${SHORT_CODE}" venv/bin/python ./steps/my_approach.py "$SHORT_CODE"
    run_step "exec_${SHORT_CODE}" venv/bin/python ./steps/execute_requests.py "$SHORT_CODE"
    run_step "eval_${SHORT_CODE}" venv/bin/python ./steps/evaluate.py "$SHORT_CODE"
done

./venv/bin/python ./steps/plot.py "AG" "DA" "DS" "ITM" "ITV" "TTV" "WA"
echo "all processing complete"