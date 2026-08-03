"""Online-Mind2Web–specific performance reporter.

Same shape as `show_performance.py` but additionally:
  - joins each saved trajectory back to the original test set via task_id
  - reports overall metrics AND a per-difficulty breakdown
    (`level` ∈ {easy, medium, hard}; also stratified by `reference_length`).

Usage:
    python examples/show_performance_o2w.py \\
        --eval-dir outputs/openforgerl_rollouts/onlinem2w/react-XXX-h3 \\
        --test-set openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet

Optional:
    --max-repeat N           limit which repeats to include
    --by-ref-length          additionally bucket by reference_length
                             (≤5 short, 6-10 mid, 11+ long)
"""
import os
import json
import pickle

import typer
import numpy as np
import pandas as pd
from tqdm import tqdm
from openai.types.chat.chat_completion import ChatCompletion
from typing import Annotated


app = typer.Typer()


# ---------------- Shared loaders (mirror show_performance.py) ----------------

# Infrastructure-side failure signatures that should NOT count as agent failures.
# Detected on Trajectory.error (which holds the traceback when an EnvError
# bubbles up). Most prominent is Azure OpenAI's content filter triggering on
# WebJudge calls — those are eval-side, not agent fault.
_INFRA_ERROR_SIGNATURES = (
    "content_filter",
    "ResponsibleAIPolicyViolation",
    "content management policy",
)

# "Site unreachable" — the start_url itself wouldn't load in env/reset (proxy
# can't tunnel, TLS/HTTP2 negotiation fails, DNS fails, site times out under
# domcontentloaded, etc). With robust_navigation=False, BrowserEnv.reset raises
# on the first goto failure and env_server returns HTTP 500; the traceback
# stored in traj.error contains one of these signatures. The agent never got
# any observation, so these are infra failures, NOT agent failures, and must
# be excluded from the pass@1 denominator.
_SITE_UNREACHABLE_SIGNATURES = (
    "Page.goto: Timeout",
    "Target page, context or browser has been closed",
    "net::ERR_HTTP2_PROTOCOL_ERROR",
    "net::ERR_TUNNEL_CONNECTION_FAILED",
    "net::ERR_NAME_NOT_RESOLVED",
    "net::ERR_CONNECTION_REFUSED",
    "net::ERR_CONNECTION_RESET",
    "net::ERR_TIMED_OUT",
    "net::ERR_ABORTED",
    "net::ERR_CERT_",   # CERT_AUTHORITY_INVALID / CERT_DATE_INVALID / etc
)


def _classify_infra_error(traj_error: str) -> str:
    """Return a short tag if traj.error matches a known infra signature, else ''.

    Tags:
      - 'content_filter'   — Azure OpenAI rejected the WebJudge call
      - 'site_unreachable' — start_url couldn't be loaded in env/reset
    Both categories are excluded from the pass@1 denominator.
    """
    if not traj_error:
        return ''
    if any(sig in traj_error for sig in _INFRA_ERROR_SIGNATURES):
        return 'content_filter'
    if any(sig in traj_error for sig in _SITE_UNREACHABLE_SIGNATURES):
        return 'site_unreachable'
    return ''


def gather_info_from_folder(task_dir: str) -> dict:
    """Read one trajectory directory's result.json + trajectory.pkl into a flat
    dict of metrics. Mirrors show_performance.py.gather_info_from_folder."""
    result_file = os.path.join(task_dir, 'result.json')
    traj_file = os.path.join(task_dir, 'trajectory.pkl')
    with open(result_file, 'r') as fread:
        result_dict = json.load(fread)
    success = result_dict['success']
    error = result_dict['error']
    with open(traj_file, 'rb') as fread:
        traj = pickle.load(fread)

    # Promote known infra-side failures (e.g. Azure content_filter on WebJudge)
    # to error=True so they drop out of the success-rate denominator.
    traj_error = getattr(traj, 'error', '') or ''
    infra_tag = _classify_infra_error(traj_error)
    if infra_tag:
        error = True
        success = False

    all_prompt_tokens = []
    all_completion_tokens = []
    for turn in traj.io_pairs:
        engine_output = turn['engine_output']
        if isinstance(engine_output, ChatCompletion):
            ptoken = engine_output.usage.prompt_tokens
            ctoken = engine_output.usage.completion_tokens
        else:
            ptoken = engine_output['usage']['prompt_tokens']
            ctoken = engine_output['usage']['completion_tokens']
        all_prompt_tokens.append(ptoken)
        all_completion_tokens.append(ctoken)
    n_turns = len(traj.io_pairs)
    total_time = sum(traj.timing.values())
    # start_url of the task — used by the site_unreachable URL frequency
    # breakdown so we can see which websites consistently fail to load.
    website = (result_dict.get('make_config') or {}).get('website', '') or ''
    return {
        'success': success,
        'error': error,
        'infra_error': infra_tag,
        'website': website,
        'n_turns': n_turns,
        'max_ptoken': max(all_prompt_tokens) if all_prompt_tokens else 0,
        'max_ctoken': max(all_completion_tokens) if all_completion_tokens else 0,
        'mean_ptoken': float(np.mean(all_prompt_tokens)) if all_prompt_tokens else 0,
        'mean_ctoken': float(np.mean(all_completion_tokens)) if all_completion_tokens else 0,
        'total_time': total_time,
        **traj.timing,
    }


def gather_info(repeat_dir: str) -> list[dict]:
    task_dirs = []
    for task_id in os.listdir(repeat_dir):
        task_dir = os.path.join(repeat_dir, task_id)
        if not os.path.exists(os.path.join(task_dir, 'result.json')):
            continue
        task_dirs.append(task_dir)

    rows = []
    repeat_base = os.path.basename(repeat_dir)
    for task_dir in tqdm(task_dirs, desc=f"Gathering {repeat_base}"):
        task_id = os.path.basename(task_dir)
        info = gather_info_from_folder(task_dir)
        info['task_id'] = task_id
        rows.append(info)
    return rows


def gather_pd(eval_dir: str, max_repeat: int) -> pd.DataFrame:
    rows = []
    for repeat_id in sorted(os.listdir(eval_dir)):
        if 'repeat_' not in repeat_id:
            continue
        repeat_idx = int(repeat_id.split('repeat_')[-1])
        if repeat_idx >= max_repeat:
            continue
        for d in gather_info(os.path.join(eval_dir, repeat_id)):
            d['repeat_idx'] = repeat_idx
            rows.append(d)
    return pd.DataFrame(rows)


# ---------------- Per-bucket reporting ------------------------------

def _format_summary(df: pd.DataFrame, label: str) -> str:
    """One-block summary (overall or per-bucket): pass@1 ± std, pass@k, pass^k,
    avg n_turns, error rate, n_tasks, n_rollouts.

    Rows flagged `error=True` (env / infra failures, e.g. Azure content_filter
    on WebJudge) are dropped from the success-rate denominator. They're still
    counted in n_rollouts so the error rate stays interpretable.
    """
    if len(df) == 0:
        return f"  {label:<14s}    (no data)"
    n_repeats = df['repeat_idx'].nunique()
    n_tasks = df['task_id'].nunique()
    n_rollouts = len(df)
    error_rate = df['error'].mean()
    mean_n_turns = df['n_turns'].mean()

    df_valid = df[~df['error'].astype(bool)]
    n_valid = len(df_valid)
    if n_valid == 0:
        return (
            f"  {label:<14s}"
            f"  n_tasks={n_tasks:>3}  n_rollouts={n_rollouts:>4}  n_valid=  0"
            f"  pass@1= (all error)  err={error_rate:>5.2%}"
            f"  avg_turns={mean_n_turns:>4.1f}"
        )

    pass_at_1 = df_valid['success'].mean()
    per_repeat = df_valid.groupby('repeat_idx')['success'].mean()
    std_p1 = per_repeat.std() if len(per_repeat) > 1 else 0.0

    # pass@k / pass^k on tasks with at least one non-error rollout.
    pass_at_k = df_valid.groupby('task_id')['success'].any().mean()
    pass_power_k = df_valid.groupby('task_id')['success'].all().mean()

    return (
        f"  {label:<14s}"
        f"  n_tasks={n_tasks:>3}  n_rollouts={n_rollouts:>4}  n_valid={n_valid:>4}"
        f"  pass@1={pass_at_1:>6.2%}±{std_p1:>5.2%}"
        f"  pass@{n_repeats}={pass_at_k:>6.2%}"
        f"  pass^{n_repeats}={pass_power_k:>6.2%}"
        f"  err={error_rate:>5.2%}"
        f"  avg_turns={mean_n_turns:>4.1f}"
    )


def _ref_length_bucket(rl) -> str:
    """Numeric bucketing aligned with the easy/medium/hard tiers in the test
    set (easy: ≤5, medium: 6-10, hard: 11+)."""
    if rl is None or (isinstance(rl, float) and np.isnan(rl)):
        return 'unknown'
    rl = int(rl)
    if rl <= 5:
        return 'short(≤5)'
    if rl <= 10:
        return 'mid(6-10)'
    return 'long(11+)'


def show_performance(
    df: pd.DataFrame,
    test_set_df: pd.DataFrame | None = None,
    by_ref_length: bool = False,
) -> None:
    n_repeats = df['repeat_idx'].nunique()
    n_tasks = df['task_id'].nunique()
    n_rollouts = len(df)

    # --- Overall block (mirrors show_performance.py output) ----------
    # Error rows (infra failures like Azure content_filter on WebJudge) are
    # excluded from pass@* denominators but still reported in error_avg.
    df_valid = df[~df['error'].astype(bool)]
    n_valid = len(df_valid)
    mean_error = df['error'].mean()
    mean_n_turns = df['n_turns'].mean()
    if n_valid > 0:
        mean_success = df_valid['success'].mean()
        per_repeat = df_valid.groupby('repeat_idx')['success'].mean()
        std_p1 = per_repeat.std() if len(per_repeat) > 1 else 0.0
        pass_at_k = df_valid.groupby('task_id')['success'].any().mean()
        pass_power_k = df_valid.groupby('task_id')['success'].all().mean()
    else:
        mean_success = 0.0
        std_p1 = 0.0
        pass_at_k = 0.0
        pass_power_k = 0.0
    if 'infra_error' in df.columns:
        n_content_filter = int((df['infra_error'] == 'content_filter').sum())
        n_site_unreachable = int((df['infra_error'] == 'site_unreachable').sum())
    else:
        n_content_filter = 0
        n_site_unreachable = 0
    max_ptokens = df['max_ptoken'].max() if 'max_ptoken' in df else 0
    mean_ctokens = df['mean_ctoken'].mean() if 'mean_ctoken' in df else 0.0
    max_total_time = df['total_time'].max() if 'total_time' in df else 0
    mean_total_time = df['total_time'].mean() if 'total_time' in df else 0

    print(
        f"[[Overall Performance ({n_repeats} repeats, {n_tasks} tasks, {n_rollouts} rollouts, {n_valid} valid, "
        f"{n_content_filter} content_filter, {n_site_unreachable} site_unreachable)]]\n"
        f"{'pass@1:':<18}{mean_success:>6.2%}±{std_p1:.2%}\t"
        f"{'pass@'+str(n_repeats)+':':<18}{pass_at_k:>8.2%}\t"
        f"{'pass^'+str(n_repeats)+':':<18}{pass_power_k:>8.2%}\n"
        f"{'error_avg:':<18}{mean_error:>8.2%}\t"
        f"{'avg_turns:':<18}{mean_n_turns:>8.2f}\n"
        f"{'max_ptokens:':<18}{max_ptokens:>8}\t"
        f"{'avg_ctokens:':<18}{mean_ctokens:>8.2f}\n"
        f"{'max_total_time:':<18}{max_total_time:>7.2f}s\t"
        f"{'avg_total_time:':<18}{mean_total_time:>7.2f}s"
    )

    # site_unreachable URL frequency breakdown — surfaces which start_urls
    # consistently fail to load so they can be added to a denylist for the
    # next run (or used to evaluate residential proxy / stealth changes).
    if 'infra_error' in df.columns and 'website' in df.columns:
        unreach = df.loc[df['infra_error'] == 'site_unreachable', 'website']
        if len(unreach) > 0:
            site_counts = unreach.value_counts()
            print(f"\n[[Unreachable sites filtered from denominator ({len(site_counts)} unique)]]")
            for url, n in site_counts.head(10).items():
                print(f"  {n:3d}  {url}")

    if test_set_df is None:
        print("\n[[Per-difficulty breakdown skipped: --test-set not provided]]")
        return

    # --- Difficulty join --------------------------------------------
    # test_set_df is expected to have columns: task_id, level, reference_length
    df = df.merge(
        test_set_df[['task_id', 'level', 'reference_length']],
        on='task_id', how='left',
    )

    n_unmatched = df['level'].isna().sum()
    if n_unmatched:
        print(
            f"\n[!] {n_unmatched}/{len(df)} rollouts have task_id not present in "
            f"the test set; they will be reported under 'unknown' difficulty."
        )
        df['level'] = df['level'].fillna('unknown')

    # --- By 3-tier difficulty ---------------------------------------
    print(f"\n[[By difficulty level]]")
    # Use canonical order easy < medium < hard
    level_order = ['easy', 'medium', 'hard']
    seen_levels = [l for l in level_order if (df['level'] == l).any()]
    extra_levels = sorted(set(df['level'].unique()) - set(level_order))
    for lvl in seen_levels + extra_levels:
        sub = df[df['level'] == lvl]
        print(_format_summary(sub, lvl))

    # --- By reference_length bucket (optional) ----------------------
    if by_ref_length:
        print(f"\n[[By reference_length bucket]]")
        df['_rl_bucket'] = df['reference_length'].apply(_ref_length_bucket)
        for bucket in ['short(≤5)', 'mid(6-10)', 'long(11+)', 'unknown']:
            sub = df[df['_rl_bucket'] == bucket]
            if len(sub) == 0:
                continue
            print(_format_summary(sub, bucket))


# ---------------- CLI -----------------------------------------------

@app.command()
def main(
    eval_dir: Annotated[str, typer.Option(help="The base_save_dir from inference_async.py (parent of repeat_*).")],
    test_set: Annotated[str, typer.Option(help="Path to original Online-Mind2Web test parquet (for difficulty join).")] = (
        "openforgeenvs/onlinem2w-molmo/om2w_data/test.parquet"
    ),
    max_repeat: Annotated[int, typer.Option(help="Max number of repeats to include.")] = 100,
    by_ref_length: Annotated[bool, typer.Option(help="Also bucket by reference_length (short/mid/long).")] = False,
):
    df = gather_pd(eval_dir, max_repeat)
    if len(df) == 0:
        print(f"No trajectories found under {eval_dir!r} (looking for repeat_*/*/result.json).")
        return

    test_set_df = None
    if test_set and os.path.exists(test_set):
        test_set_df = pd.read_parquet(test_set)
        # task_id in trajectory dir might be the gid (which prepare_dataset uses
        # task_id / task_dir directly). Normalize to str for join robustness.
        test_set_df['task_id'] = test_set_df['task_id'].astype(str)
        df['task_id'] = df['task_id'].astype(str)
    else:
        if test_set:
            print(f"[!] test_set path not found: {test_set} — skipping difficulty join.")

    show_performance(df, test_set_df=test_set_df, by_ref_length=by_ref_length)


if __name__ == "__main__":
    app()
