from verl.experimental.dataset.sampler import AbstractCurriculumSampler
import numpy as np


class StepCurriculumSampler(AbstractCurriculumSampler):
    """curriculum learning based on row["extra_info"]["min_steps"]

    Args:
        AbstractCurriculumSampler (_type_): _description_
    """
    def __init__(self, data_source, data_config):
        self.data_source = data_source
        self.config = data_config.sampler
        self.stage = 0

        self.thresholds = list(self.config.thresholds)
        self.config.max_promote_trajs = int(self.config.max_promote_trajs)
        self.config.min_promote_trajs = int(self.config.min_promote_trajs)
        self.config.promote_success = float(self.config.promote_success)
        
        self.buckets = self._build_buckets()
        self.rng = np.random.default_rng(self.config.get("seed", 0))
        self.success_ema = 0.0
        self.n_seen = 0
        self.n_update_steps = 0
        self.seen_all_stages = False

        self._lifelong_stats = {}
        return

    def _min_steps(self, idx):
        row = self.data_source.dataframe[int(idx)]
        return row["extra_info"]["min_steps"]

    def _build_buckets(self):
        buckets = []
        prev = 0
        for threshold in self.thresholds:
            bucket = [
                i for i in range(len(self.data_source))
                if prev < self._min_steps(i) <= threshold
            ]
            buckets.append(bucket)
            prev = threshold
        return buckets

    def __iter__(self):
        while True:
            if self.seen_all_stages:
                # sample proporitionally to self._lifelong_stats
                # higher weights for lower success stages
                stage_to_success = {stage: np.mean(stats['successes']) for stage, stats in self._lifelong_stats.items()}
                weights = np.array([1.0 - stage_to_success.get(stage, 0.0) for stage in range(len(self.buckets))])
                weights /= weights.sum()
                stage = self.rng.choice(len(self.buckets), p=weights)
            else:
                stage = self.stage
            active = self.buckets[stage]
            idx = int(self.rng.choice(active))
            print(f"[DEBUG] sampling from stage {stage} with {len(self.buckets[stage])} samples -> {idx=}")
            yield idx

    def __len__(self):
        return len(self.data_source)

    def update(self, batch): 
        # 0. compute trajectory-level success from batch
        tids = batch.non_tensor_batch['tid']
        turn_success = (batch.batch["token_level_rewards"].sum(dim=-1).cpu().numpy()) > 1e-6
        traj_success = {}
        for tid, turn_success in zip(tids, turn_success):
            if tid not in traj_success:
                traj_success[tid] = turn_success
            else:
                traj_success[tid] = traj_success[tid] or turn_success
        success = list(traj_success.values())

        # 1. compute ema and other stats
        batch_success = float(np.mean(success))
        beta = 0.8 # 0.8=after 5 iter, weight decays to 1/e. 0.9=after 10 iter
        self.n_update_steps += 1
        self.n_seen += len(success)

        self.success_ema = beta * self.success_ema + (1 - beta) * batch_success
        bias_correction = 1 - beta ** self.n_update_steps
        success_ema_corrected = self.success_ema / bias_correction

        if self.stage not in self._lifelong_stats:
            self._lifelong_stats[self.stage] = {
                'successes': []
            }
        self._lifelong_stats[self.stage]['successes'].extend(success)
        _lifelong_stats = {stage: np.mean(stats['successes']) for stage, stats in self._lifelong_stats.items()}
        print((
            f"Stage {self.stage} | Current Batch Success: {batch_success:.3f} | "
            f"New Success EMA: {success_ema_corrected:.3f} | "
            f"Seen: {self.n_seen} | "
            f"lifelong stats: {_lifelong_stats}"
        ))

        # move up a bucket IFF we have at least seen min_promote_trajs trajectories or we have seen too many already
        # and the success EMA is above promote_success
        # if we have seen all stages, stage becomes random
        if (
            self.n_seen >= self.config.max_promote_trajs
            or (
                self.n_seen >= self.config.min_promote_trajs
                and success_ema_corrected >= self.config.promote_success
            )
        ):
            self.stage += 1
            self.success_ema = 0.0
            self.n_seen = 0
            self.n_update_steps = 0

        if self.stage >= len(self.buckets):
            self.seen_all_stages = True
        return
