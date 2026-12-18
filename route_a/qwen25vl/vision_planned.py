"""Compiled/planned runner for the Qwen vision scaffold (server-side).

`QwenVisionPlannedPrefill` is `examples/bert/planned.EncoderPlannedPrefill` (the
class VitPlannedPrefill uses) plus **pooled PCMM staging** copied from
`examples/sana/planned.py:406-517`:

* session env `PC_PCMM_WEIGHTS_PER_PROGRAM=1` makes `PcmmPlan::fit`
  (`crates/pc-py/src/pcmm.rs:223-240`) size one weight buffer per shape and the
  driver upload/evicts per stage (`Session.pcmm_upload` / `pcmm_evict`,
  `session.rs:2038-2065`; `Program.pcmm_linears`, `program.rs:230-234`);
* `setup` uploads only stage 0's linears when pooled (`self.sess.pcmm_stats()["pooled"]`);
  `run` calls `stage_weights(b)` before each `Program.run`;
* CUDA graphs are incompatible with pooled weights (`session.rs:1799-1801`):
  pass `--graphs` only with `PC_PCMM_WEIGHTS_PER_PROGRAM=0`.

Without the pooled switch this falls back to the all-resident upload of
`EncoderPlannedPrefill.setup` (fine for the vision tower: 32 x ~58 MB = 1.9 GB).
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np

from perseus import _pc
from perseus.examples.bert.planned import EncoderPlannedPrefill
from perseus.impl.driver import plan_rot_scope, register_levels
from perseus.impl.pcmm import session_specs
from perseus.impl.prefill import PlannedPrefill


class QwenVisionPlannedPrefill(EncoderPlannedPrefill):
    """One compiled Program per stage (stem+block0, block1..31); optional pooled PCMM."""

    def __init__(self, model, plan_dir, config, keys, **kw):
        super().__init__(model, plan_dir, config, keys, **kw)
        self._planes = {}
        self._wres = set()
        self.pooled = False

    def _rows_in(self, rows):
        return np.asarray(rows, dtype=np.float64)

    def linears(self):
        out = {}
        for b in range(self.model.n_layers):
            # `pcmm_weights(b)` is keyed by bare roles ("qkv", ...); keep every
            # block by the linear's own name ("b0.qkv", "b1.qkv", ...), or block 1
            # overwrites block 0 and the session declares only the last block.
            for lin in self.model.pcmm_weights(b).values():
                out[lin.name] = lin
        for lin in self.model.extra_linears():
            out[lin.name] = lin
        return out

    def planes(self, nm):
        """The linear's digit planes as bytes (cached; host memory, like SANA's `planes`)."""
        if nm not in self._planes:
            self._planes[nm] = np.ascontiguousarray(self.linears()[nm].Wd, dtype=np.int8).tobytes()
        return self._planes[nm]

    def stage_weights(self, b):
        """Pooled PCMM weights: evict what stage b does not finish, upload what it does."""
        if not self.pooled:
            return 0
        need = self.stage_lins[b]
        gone = sorted(self._wres - need)
        if gone:
            self.sess.pcmm_evict(gone)
        new = sorted(need - self._wres)
        pin = os.environ.get("VISION_PCMM_PINNED", "") not in ("", "0")
        for nm in new:
            if pin:
                seen = self.__dict__.setdefault("_pinned", set())
                self.sess.pcmm_upload(nm, b"" if nm in seen else self.planes(nm), True)
                seen.add(nm)
            else:
                self.sess.pcmm_upload(nm, self.planes(nm))
        self._wres = set(need)
        return len(new)

    def setup(self, rows):
        """`EncoderPlannedPrefill.setup` + pooled PCMM (upload stage 0 only; `run` stages)."""
        if not hasattr(self, "progs"):
            self.prepare(rows)
        t0 = time.time()
        progs = [self.progs[lab] for lab in self.labels]
        self.alias, uniq = {}, {}
        for b, p in enumerate(progs):
            r, lab = self.recs[b], self.labels[b]
            for nm, lv, _d, form in p.pt_refs:
                v = np.ascontiguousarray(r.pts[nm])
                key = "v/" + hashlib.blake2b(v.tobytes(), digest_size=12).hexdigest()
                store = f"{lab}/{nm}" if (form == "at_use" or nm.startswith("pt_")) else nm
                self.alias.setdefault(lab, {})[store] = key
                uniq.setdefault((key, lv), v)
        n_pts = len(uniq)
        top = _pc.chain_limbs(self.cfg["chain.preset"])
        pt_rows = self.pt_rows and max(self.pt_rows, top - min((lv for _k, lv in uniq), default=top))
        lins = self.linears()
        t = self.model.rt.dims.t
        specs = session_specs(lins.values(), t)
        if os.environ.get("VISION_DEBUG"):
            self.log(f"[debug] model.n_layers={self.model.n_layers} linears={sorted(lins)} specs={[s[0] for s in specs]}")
        self.rot_keys = plan_rot_scope(self.plan_dir, progs)
        reg_levels = register_levels(self.n_regs, [(progs[b], j, r) for b in range(self.n_stages)
                                                   for j, r in self.reg[b]])
        self.sess = _pc.Session(self.cfg, self.keys, pool=self.pool, pt_slots=n_pts + 8, programs=progs,
                                regs=self.n_regs, pt_rows=pt_rows, stc_cache=self.stc_cache,
                                pcmm=specs or None, pcmm_cf=self.pcmm_cf, check_meta=self.check_meta, ccmm=False,
                                reg_levels=reg_levels, pt_levels=[lv for _k, lv in uniq], **self.session_kw())
        self.store = self.sess.pt_store
        for b, p in enumerate(progs):
            p.bind(self.sess, self.store)
            p.alias_pts(self.alias.get(self.labels[b], {}))
        self.sess.complete_setup()
        self.fhe = self.sess.fhe
        self.pooled = bool(specs) and bool(self.sess.pcmm_stats()["pooled"])
        self.stage_lins = [set(p.pcmm_linears) for p in progs]
        self._planes = {}
        self._wres = set()
        if not self.pooled:
            for lin in lins.values():
                self.sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes())
        else:
            self.stage_weights(0)
        self.sess.drop_secret()
        staged = self.store.stage([(key, lv, v) for (key, lv), v in uniq.items()])
        n_refs = sum(len({(nm, lv) for nm, lv, _d, _f in p.pt_refs}) for p in progs)
        self.setup_s = time.time() - t0
        pool = f" pooled per stage (most one finishes {max(map(len, self.stage_lins))})" if self.pooled else " resident"
        self.log(f"[vision-planned] {len(progs)} programs, {self.n_regs} registers, {n_refs} plaintext keys = "
                 f"{n_pts} distinct ({staged} staged), {len(specs)} PCMM linears{pool}, "
                 f"rotation keys {self.rot_keys[0]}; record {self.record_s:.1f} s, compile {self.compile_s:.1f} s, "
                 f"session {self.sess.setup_seconds()[0]:.1f} s (keygen {self.sess.setup_seconds()[1]:.1f}), "
                 f"setup total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def run(self, on_block=None, vals=None, x0=None):
        """Per stage: pooled weights, then `Program.run`; registers ping-pong (as SANA)."""
        if x0 is None:
            vals = self.in_vals if vals is None else vals
            x0 = [self.fhe.encrypt(v, lv, dg) for v, (lv, dg) in zip(vals, self.in_metas[0])]
        for b in range(self.n_stages):
            self.stage_weights(b)
            src = x0 if b == 0 else [reg for _j, reg in self.reg[b - 1]]
            info = self.progs[self.labels[b]].run([src[j] for j in self.in_pos[b]], list(self.reg[b]))
            if on_block is not None:
                on_block(b, info)
        return [reg for _j, reg in self.reg[self.n_stages - 1]]

    def hidden(self, b=None):
        return PlannedPrefill.hidden(self, b)
