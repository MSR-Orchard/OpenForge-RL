set -x

### Offline re-scoring of a browser rollout dir.
###
###   om2w        AgentTrek protocol (o4-mini, 1 call, final frame, lenient)
###               -> score_agenttrek_om2w.py
###   webvoyager  WebVoyager OFFICIAL auto_eval (gpt-4o, last-3 screenshots +
###               final response, SUCCESS/FAILURE, full FARA-595 denominator)
###               -> score_webvoyager_official.py
###
### You usually do NOT need this for OM2W: run_browser_om2w.sh already runs the
### AgentTrek judge IN-ENV (--reward-mode agenttrek), so its own success_rate IS
### the score. Use this to re-judge an existing run, or to score WebVoyager.
###
### NOTE: RL training uses a DIFFERENT judge on purpose --
### train_browser_grpo_qwen3vl8b-megatron.sh builds its parquet with
### --reward-mode openwebrl_actionhistory (gpt-4.1, 3 screenshots + action
### history). Training reward and eval score are not comparable.
###
###   bash examples/inference/run_eval_browser.sh om2w       <RUN_DIR> [<RUN_DIR> ...]
###   bash examples/inference/run_eval_browser.sh webvoyager <RUN_DIR> [<RUN_DIR> ...]

BENCH=$1
shift

if [ "$#" -eq 0 ]; then
    echo "usage: $0 {om2w|webvoyager} <RUN_DIR> [<RUN_DIR> ...]"
    exit 1
fi
RUN_DIRS=("$@")


### judge endpoint (Azure Foundry)
eval_base_url="https://rolloutserv-foundry.services.ai.azure.com/openai/v1"
eval_api_key=xxx


case "$BENCH" in
  om2w)
    ### concurrency stays modest: the o4-mini endpoint rate-limits (429)
    python examples/inference/score_agenttrek_om2w.py "${RUN_DIRS[@]}" \
        --eval-model o4-mini \
        --eval-base-url $eval_base_url \
        --eval-api-key $eval_api_key \
        --concurrency 4 \
        --limit 0
    ;;
  webvoyager)
    ### FARA-595 task list; does NOT ship with the repo
    task_file=/data/xxx/data/webvoyager_fara595.jsonl
    if [ ! -f "$task_file" ]; then
        echo "missing task file: $task_file"
        exit 1
    fi
    python examples/inference/score_webvoyager_official.py "${RUN_DIRS[@]}" \
        --eval-model gpt-4o \
        --eval-base-url $eval_base_url \
        --eval-api-key $eval_api_key \
        --task-file $task_file \
        --judge-max-images 3 \
        --concurrency 8
    ;;
  *)
    echo "usage: $0 {om2w|webvoyager} <RUN_DIR> [<RUN_DIR> ...]"
    exit 1
    ;;
esac
