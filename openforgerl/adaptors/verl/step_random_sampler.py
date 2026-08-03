from verl.experimental.dataset.sampler import AbstractCurriculumSampler
import numpy as np


class StepRandomSampler(AbstractCurriculumSampler):
    """curriculum learning based on row["extra_info"]["min_steps"]

    Args:
        AbstractCurriculumSampler (_type_): _description_
    """
    def __init__(self, data_source, data_config):
        self.data_source = data_source
        self.config = data_config.sampler

        self.thresholds_fn = eval(self.config.thresholds_fn)
        self.rng = np.random.default_rng(self.config.get("seed", 0))

        self._idx = 0
        return

    def _min_steps(self, idx):
        row = self.data_source.dataframe[int(idx)]
        return row["extra_info"]["min_steps"]

    def __iter__(self):
        while True:
            curr_idx = self._idx % len(self.data_source)
            min_steps = self._min_steps(curr_idx)
            if not self.thresholds_fn(self.rng, min_steps):
                print(f"[DEBUG] skipping idx {curr_idx} ({self._idx}) with min_steps {min_steps}")
                self._idx += 1
                continue

            yield curr_idx
            self._idx += 1

    def __len__(self):
        return len(self.data_source)

    def update(self, batch): 
        return
