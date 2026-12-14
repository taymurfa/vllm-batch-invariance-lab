"""Experimental worker hook for the measured QKV tile candidate; no source edits."""

import os


class QKVCandidateWorker:
    def init_worker_extension(self):
        import torch
        import vllm.model_executor.determinism.batch_invariant as bi

        self.lab_original_config = bi._get_matmul_config
        if os.environ.get("LAB_QKV_CANDIDATE") != "1":
            return
        original = self.lab_original_config

        def select(m, n, k, dtype, default):
            config = original(m, n, k, dtype, default)
            if (n, k) == (4096, 2048) and dtype == torch.bfloat16 and 2048 <= m <= 4096:
                return {**config, "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128,
                        "num_warps": 8, "num_stages": 3}
            return config

        bi._get_matmul_config = select

    def destroy_worker_extension(self):
        import vllm.model_executor.determinism.batch_invariant as bi
        bi._get_matmul_config = self.lab_original_config
