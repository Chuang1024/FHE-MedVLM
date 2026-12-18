"""Decoder-prefill PCMM pooling: SANA's per-stage upload/evict driver for Llama.

Copy of `examples/llama/planned.LlamaPlannedPrefill` with the only change being
how PCMM weights are staged (see design §8.1):

* `PC_PCMM_WEIGHTS_PER_PROGRAM=1` in the plan's `runtime=` line (process env
  before `Session(...)`): `PcmmPlan::fit` (crates/pc-py/src/pcmm.rs:165-240)
  sizes one weight buffer per shape, and the driver uploads a stage's linears
  before it runs and evicts the rest (`Session.pcmm_upload` / `pcmm_evict`,
  session.rs:2038-2063; `Program.pcmm_linears`, program.rs:230-234);
* CUDA graphs are incompatible (`session.rs:1799-1801`): do NOT pass `--graphs`;
* the plan itself is unchanged (pooling only moves uploads/evicts; it does not
  change the op stream / levels).  `--graphs` is a run switch; if the shipped
  repro used graphs, a planned run without it still binds the same plan (as
  `vit/run_prefill.py` does).

Usage (server, Perseus venv; Qwen decoder runner would subclass the same way):

    from route_a.qwen25vl.pcmm_pool import PooledLlamaPlannedPrefill, pooled_runtime
    rt = pooled_runtime()                       # PC_PCMM_WEIGHTS_PER_PROGRAM=1, ...
    run = PooledLlamaPlannedPrefill(model, plan_dir, plan_config(plan, graphs=False), keys,
                                    work_dir=work, log=print)
    run.prepare(toks)
    run.setup(toks)                             # pooled: only stage 0 uploaded
    run.run(vals=run.input_values(toks))

Status: written from the audited Perseus sources; **not executed locally** (no
compiled `perseus._pc` on the workstation).  Verify with a 1-block run and
`run.sess.pcmm_stats()["pooled"] is True` + `run.sess.mem_report` first.
"""
from __future__ import annotations

import os
import time

import numpy as np

from perseus.examples.llama.planned import LlamaPlannedPrefill

POOL_ENV = "PC_PCMM_WEIGHTS_PER_PROGRAM"
STC_ENV = "PC_STC_CACHE_PER_PROGRAM"


def pooled_runtime(rt: dict | None = None, *, stc_per_program: bool = True) -> dict:
    """The runtime switches for pooled PCMM prefill (adds the two SANA levers)."""
    out = dict(rt or {})
    out[POOL_ENV] = "1"
    if stc_per_program:
        out.setdefault(STC_ENV, "1")
    return out


class PooledLlamaPlannedPrefill(LlamaPlannedPrefill):
    """`LlamaPlannedPrefill` with per-stage PCMM upload/evict (SANA driver)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._planes: dict[str, bytes] = {}
        self._wres: set[str] = set()
        self.pooled = False
        self.stage_lins: list[set[str]] = []

    def planes(self, nm: str) -> bytes:
        if nm not in self._planes:
            self._planes[nm] = np.ascontiguousarray(self.linears()[nm].Wd, dtype=np.int8).tobytes()
        return self._planes[nm]

    def stage_weights(self, b: int) -> int:
        """Pooled: evict stage b's non-linears, upload the ones it does not have resident."""
        if not self.pooled:
            return 0
        need = self.stage_lins[b]
        gone = sorted(self._wres - need)
        if gone:
            self.sess.pcmm_evict(gone)
        new = sorted(need - self._wres)
        pin = os.environ.get("POOL_PCMM_PINNED", "") not in ("", "0")
        for nm in new:
            if pin:
                seen = self.__dict__.setdefault("_pinned", set())
                self.sess.pcmm_upload(nm, b"" if nm in seen else self.planes(nm), True)
                seen.add(nm)
            else:
                self.sess.pcmm_upload(nm, self.planes(nm))
        self._wres = set(need)
        return len(new)

    def setup(self, toks):
        """`LlamaPlannedPrefill.setup` (examples/llama/planned.py:214-246) with the
        pooled branch: upload stage 0 instead of every linear."""
        if not hasattr(self, "progs"):
            self.prepare(toks)
        t0 = time.time()
        kw = self.session_kwargs()
        progs, uniq, lins, specs = kw["programs"], self._uniq, self._lins, kw["pcmm"] or []
        n_pts = len(uniq)
        self.sess = self.open_session(kw)
        self.store = self.sess.pt_store
        for b, p in enumerate(progs):
            p.bind(self.sess, self.store)
            p.alias_pts(self.alias.get(self.labels[b], {}))
        self.sess.complete_setup()
        self.fhe = self.sess.fhe
        self.pooled = bool(specs) and bool(self.sess.pcmm_stats()["pooled"])
        self.stage_lins = [set(p.pcmm_linears) for p in progs]
        self._planes, self._wres = {}, set()
        tw = time.time()
        if not self.pooled:
            for lin in lins.values():
                self.sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes())
        else:
            self.stage_weights(0)
        self.upload_s = time.time() - tw
        if self.ccmm:
            self.calibrate_ccmm()
        self.sess.drop_secret()
        staged = self.store.stage([(key, lv, v) for (key, lv), v in uniq.items()])
        n_refs = sum(len({(nm, lv) for nm, lv, _d, _f in p.pt_refs}) for p in progs)
        self.setup_s = time.time() - t0
        pool = f" (pooled: most one stage finishes {max(map(len, self.stage_lins))})" if self.pooled else ""
        self.log(f"[planned] {len(progs)} programs, {self.n_regs} registers, {n_refs} plaintext keys = {n_pts} "
                 f"distinct ({staged} staged), {len(specs)} PCMM linears{pool} "
                 f"(upload {self.upload_s:.1f} s); record {self.record_s:.1f} s, compile {self.compile_s:.1f} s, "
                 f"session {self.sess.setup_seconds()[0]:.1f} s (keygen {self.sess.setup_seconds()[1]:.1f}), "
                 f"setup total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def run(self, on_block=None, vals=None, x0=None):
        """`PlannedPrefill.run` (impl/prefill.py:2180-2197) + `stage_weights(b)` per stage."""
        if x0 is None:
            vals = self.in_vals if vals is None else vals
            x0 = [self.fhe.encrypt(v, lv, dg) for v, (lv, dg) in zip(vals, self.in_metas[0])]
        info = []
        for b in range(self.n_stages):
            self.stage_weights(b)
            p = self.progs[self.labels[b]]
            if b == 0:
                ins = [x0[j] for j in self.in_pos[0]]
            else:
                prev = [reg for _j, reg in self.reg[b - 1]]
                ins = [prev[j] for j in self.in_pos[b]]
            info.append(p.run(ins, list(self.reg[b])))
            if on_block is not None:
                on_block(b, info[-1])
        return [reg for _j, reg in self.reg[self.n_stages - 1]]


if __name__ == "__main__":
    print("pooled runtime keys:", pooled_runtime())
    print("see design_qwen25vl_perseus.md §8.1 for the 1-block verification recipe")
