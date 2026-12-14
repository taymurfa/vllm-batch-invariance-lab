"""Capture every monitored JIT event and its experimental phase."""

import gc
import time
from qkv_candidate_worker import QKVCandidateWorker


class QKVRepeatWorker(QKVCandidateWorker):
    def init_worker_extension(self):
        QKVCandidateWorker.init_worker_extension(self)
        import vllm.utils.jit_monitor as monitor
        self.lab_repeat_current_phase = {"name": "initialization", "cell": None}
        self.lab_repeat_jit_events = []
        self.lab_repeat_gc_events = []
        def record_gc(event, info):
            self.lab_repeat_gc_events.append({"wall_ns": time.time_ns(), "event": event,
                "generation": info["generation"], "phase": self.lab_repeat_current_phase.copy()})
        self.lab_repeat_gc_callback = record_gc
        gc.callbacks.append(record_gc)
        self.lab_repeat_original_handler = monitor._handle_jit_event
        original = self.lab_repeat_original_handler

        def record(**event):
            self.lab_repeat_jit_events.append({"wall_ns": time.time_ns(),
                "phase": self.lab_repeat_current_phase.copy(), **event})
            return original(**event)

        monitor._handle_jit_event = record

    def lab_repeat_phase(self, phase):
        self.lab_repeat_current_phase = phase

    def lab_repeat_report(self):
        import torch
        import vllm.model_executor.determinism.batch_invariant as bi
        from matmul_probe import DEFAULT
        configs = [{"m": m, "config": bi._get_matmul_config(
            m, 4096, 2048, torch.bfloat16, DEFAULT.copy())}
            for m in [2047, 2048, 4096, 4097]]
        return {"jit_events": self.lab_repeat_jit_events,
                "gc_events": self.lab_repeat_gc_events, "qkv_boundary_configs": configs}

    def destroy_worker_extension(self):
        import vllm.utils.jit_monitor as monitor
        gc.callbacks.remove(self.lab_repeat_gc_callback)
        monitor._handle_jit_event = self.lab_repeat_original_handler
        QKVCandidateWorker.destroy_worker_extension(self)
