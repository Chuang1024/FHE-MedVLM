"""Secret-free evaluator for the ViT-GPT-2 encrypted pipeline: two sequential served phases.

One evaluator process, two ``perseus.serve.server.serve_one`` sessions, one client secret that the
evaluator never sees:

1. **encoder phase**: records / compiles ``VitGpt2Encoder`` + ``VitPlannedPrefill`` (blocked PCMM
   prefill, PF_NCH=1024, PF_LAST_QUERY=0, 13 stages: 12 ViT blocks + xkv) on the CPU twin;
   serves the key manifest; on the client's bundle builds the real session with
   ``_pc.Session.from_bundle`` (replicating ``EncoderPlannedPrefill.setup``: bind programs,
   alias plaintexts, ``complete_setup``, ``pcmm_upload``, stage plaintexts, drop the secret),
   imports the client's encrypted image frames, runs the encoder, exports the 432 xkv cache
   states as limbs and keeps them in memory (host side; the session is closed after the phase),
   returning only small metadata.
2. **decoder phase**: builds the CPU twin (``decoder_runner.build_fake_model`` + ``fill_plain``
   with the public calibration encoder output; ``cross_metas`` from the encoder plan), records /
   compiles the decoder generation plan (``VitGpt2GenerateRun`` / ``GenRecorder``: blocks
   0..11, tail, CutMax, feedback stage, block_0_feedback), serves the key manifest; on the
   client's bundle builds the session with ``from_bundle``, imports the encoder's 432 xkv limbs
   into the decoder's session (``give_kv`` / ``import_cts``), takes the client's encrypted BOS
   row for token 0, runs 16 fixed encrypted steps (no EOS stop), exports each step's LM-head
   logits frame and CutMax z frame, and returns ``[logits_0, z_0, ..., logits_15, z_15]`` plus
   per-step server timings.

The evaluator never receives the image or pixels, never has the client secret, and asserts
``not sess.has_secret`` / ``not fhe.has_secret_key`` at every stage; a decrypt attempt on the
session must be refused (``secret_probe``).

    python -m experiments.perseus_vit_gpt2.evaluator --run-dir RUN --enc-plan PLAN --dec-plan PLAN

See ``docs/SERVING.md`` and ``scripts/run_e2e.sh``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO = EXPERIMENT_DIR.parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from . import generation, weights as W  # noqa: E402

Z_BOUND = 4.0                         # CutMax's z bound (perseus.serve.gpt2_decode)
ENC_PLAN_DEFAULT = os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_encoder")
DEC_PLAN_DEFAULT = os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_decoder")
CALIB_IMAGE_DEFAULT = os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "calibration",
                                   "coco_airplane_000000005477.jpg")


def _ensure_perseus():
    try:
        import perseus  # noqa: F401
        return
    except ImportError:
        pass
    cands = []
    if os.environ.get("PERSEUS_PYTHON"):
        cands.append(Path(os.environ["PERSEUS_PYTHON"]))
    if os.environ.get("PERSEUS_DIR"):
        cands.append(Path(os.environ["PERSEUS_DIR"]) / "python")
    for base in (_REPO.parent, _REPO.parent.parent):
        cands.append(base / "perseus" / "python")
    for c in cands:
        if (c / "perseus" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    raise SystemExit("perseus is not importable: set PERSEUS_PYTHON=/path/to/perseus/python or use the venv")


# ── configs / contract helpers (identical formulas to client.py) ───────────────────────────────────────────────────

def enc_config(plan, graphs: bool = False):
    """The encoder Config (``perseus.examples.bert.planned.plan_config``), replicated without importing the prefill
    modules: they read PF_* switches at import time and must be imported only after the encoder env is exported."""
    _ensure_perseus()
    from perseus import config as pcfg
    from perseus._paths import resolve
    plan = Path(resolve(str(plan)))
    cfg = pcfg.preset("n32_gpt2_prefill")
    first = sorted(plan.glob("block_*_placement.json"))[:1]
    if first:
        env = (json.loads(first[0].read_text()).get("capture_env") or {}).get("env") or {}
        cfg = cfg.with_env({k: str(v) for k, v in env.items() if v is not None})
    cfg = pcfg.plan_runtime(str(plan), "n32", base=cfg)
    cfg["exec.use_graphs"] = bool(graphs)
    return cfg


def dec_config(plan, chain: str = "n32"):
    _ensure_perseus()
    from perseus import config as pcfg
    from perseus._paths import resolve
    return pcfg.plan_runtime(resolve(str(plan)), chain, base=pcfg.preset(generation.DECODE_PRESET))


def chain_of(cfg) -> str:
    return str(cfg["chain.preset"] or "n32")


def resolve_configs_path(plan: str, explicit: str | None, kind: str, log=print) -> str:
    if explicit:
        for cand in (explicit, str(Path(explicit).resolve())):
            if os.path.exists(cand):
                return cand
        raise SystemExit(f"--{kind}-configs {explicit}: no such file")
    cmd = os.path.join(str(plan), "PLAN_CMD.txt")
    if os.path.exists(cmd):
        for line in open(cmd, encoding="utf-8"):
            if line.startswith("configs="):
                raw = line[len("configs="):].split()[0]
                cands = [raw, os.path.join(str(_REPO), raw)]
                try:
                    from perseus._paths import resolve as _resolve
                    cands.append(_resolve(raw))
                except Exception:
                    pass
                for cand in cands:
                    if cand and os.path.exists(cand):
                        log(f"[cfg] {kind} configs from {plan}/PLAN_CMD.txt: {cand}")
                        return cand
                log(f"[cfg] WARNING: {plan}/PLAN_CMD.txt configs={raw} not found; falling back")
    ours = os.path.join(str(EXPERIMENT_DIR), "configs", f"{kind}_configs.json")
    if os.path.exists(ours):
        log(f"[cfg] {kind} configs: {ours}")
        return ours
    raise SystemExit(f"no {kind} configs: pass --{kind}-configs or build {ours}")


# ── session helpers ────────────────────────────────────────────────────────────────────────────────────────────────

def _no_secret_flags(sess, fhe) -> tuple[bool, bool]:
    return bool(sess.has_secret), bool(fhe.has_secret_key)


def _free_gb(fhe):
    try:
        return round(float(fhe.mem_info()[0]) / 2**30, 2)
    except Exception:
        return None


def assert_no_secret(sess, fhe, where: str, probe_ct=None):
    """Assert the session/fhe hold no secret; optionally prove a decrypt attempt is refused."""
    hs, hk = _no_secret_flags(sess, fhe)
    if hs or hk:
        raise RuntimeError(f"{where}: evaluator session holds a secret (has_secret={hs}, has_secret_key={hk})")
    if probe_ct is None:
        return "not-probed"
    try:
        fhe.decrypt_slots_complex(probe_ct)
    except Exception as e:
        msg = str(e)
        if "no secret" not in msg.lower() and "holds no secret" not in msg.lower():
            # any refusal is fine for the isolation gate; keep the message short in the log
            return f"refused: {type(e).__name__}: {msg[:120]}"
        return "refused: session holds no secret"
    raise RuntimeError(f"{where}: decrypt succeeded without a secret: evaluator holds the client key")


def purge_perseus(log=print):
    """Drop Perseus modules after the encoder phase so the decoder phase imports its own env-bound constants.

    ``impl.activation``/``poly``/``attention`` read some switches at import time; the encoder and decoder
    plans were captured under different envs, so the decoder phase must import them afresh (as a separate
    process would). ``perseus._pc`` (the native extension) is kept."""
    keep = {"perseus", "perseus._pc"}
    names = [n for n in list(sys.modules) if n == "perseus" or n.startswith("perseus.")]
    for n in names:
        if n not in keep:
            sys.modules.pop(n, None)
    for n in ("experiments.perseus_vit_gpt2.encoder", "experiments.perseus_vit_gpt2.encoder_runner"):
        sys.modules.pop(n, None)
    log(f"[eval] purged {len(names) - len([n for n in names if n in keep])} perseus modules between phases")


# ── encoder handler ───────────────────────────────────────────────────────────────────────────────────────────────

class ServedVitPlannedPrefill:
    """Factory for a ``VitPlannedPrefill`` whose real session is built from the client's key bundle.

    ``EncoderPlannedPrefill.setup`` hardcodes ``_pc.Session(...)``; this subclass only swaps that call for
    ``_pc.Session.from_bundle`` (the plan's programs, plaintext aliases, PCMM upload and staged plaintexts are
    replicated verbatim from ``EncoderPlannedPrefill.setup``)."""

    @staticmethod
    def make(model, plan_dir, config, keys, *, work_dir, log=print, **kw):
        _ensure_perseus()
        from perseus.examples.vit.planned import VitPlannedPrefill
        from perseus.impl.pcmm import session_specs

        class Served(VitPlannedPrefill):
            bundle = None

            def open_session(self, kw_inner):
                from perseus import _pc
                return _pc.Session.from_bundle(self.cfg, self.keys, self.bundle, **kw_inner)

            def setup(self, rows):
                """``EncoderPlannedPrefill.setup`` with ``open_session`` (``from_bundle``)."""
                import hashlib
                from perseus import _pc
                from perseus.impl.driver import plan_rot_scope, register_levels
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
                self.rot_keys = plan_rot_scope(self.plan_dir, progs)
                reg_levels = register_levels(self.n_regs, [(progs[b], j, r) for b in range(self.n_stages)
                                                           for j, r in self.reg[b]])
                self.sess = self.open_session(dict(
                    pool=self.pool, pt_slots=n_pts + 8, programs=progs, regs=self.n_regs, pt_rows=pt_rows,
                    stc_cache=self.stc_cache, pcmm=specs or None, pcmm_cf=self.pcmm_cf,
                    check_meta=self.check_meta, ccmm=self.ccmm, reg_levels=reg_levels,
                    pt_levels=[lv for _k, lv in uniq], **self.session_kw()))
                self.store = self.sess.pt_store
                for b, p in enumerate(progs):
                    p.bind(self.sess, self.store)
                    p.alias_pts(self.alias.get(self.labels[b], {}))
                self.sess.complete_setup()
                self.fhe = self.sess.fhe
                for lin in lins.values():
                    self.sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes())
                if self.ccmm:
                    self.calibrate_ccmm()
                self.after_setup()
                self.sess.drop_secret()
                staged = self.store.stage([(key, lv, v) for (key, lv), v in uniq.items()])
                n_refs = sum(len({(nm, lv) for nm, lv, _d, _f in p.pt_refs}) for p in progs)
                self.setup_s = time.time() - t0
                self.log(f"[planned] {len(progs)} programs, {self.n_regs} registers, {n_refs} plaintext keys = "
                         f"{n_pts} distinct ({staged} staged), {len(specs)} PCMM linears, rotation keys "
                         f"{self.rot_keys[0]}; record {self.record_s:.1f}s, compile {self.compile_s:.1f}s, "
                         f"session {self.sess.setup_seconds()[0]:.1f}s (keygen {self.sess.setup_seconds()[1]:.1f}), "
                         f"setup total {self.setup_s:.1f}s")
                self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
                return self

        return Served(model, plan_dir, config, keys, work_dir=work_dir, log=log, **kw)


def stage_input_metas(run):
    """The block-0 input ``(level, deg)`` list in stage-input order (``run.run(x0=...)`` order)."""
    p0 = run.progs[run.labels[0]]
    prog_ins = list(p0.inputs)
    in_pos = list(run.in_pos[0])
    n = len(run.in_metas[0])
    if len(prog_ins) != len(in_pos):
        raise RuntimeError(f"block 0: {len(prog_ins)} program inputs, {len(in_pos)} positions")
    metas = [None] * n
    for i, j in enumerate(in_pos):
        if not (0 <= j < n):
            raise RuntimeError(f"block 0: input position {j} out of range {n}")
        metas[j] = (int(prog_ins[i][1]), int(prog_ins[i][2]))
    if any(m is None for m in metas):
        raise RuntimeError(f"block 0: input metas {metas} do not cover every stage input")
    return metas


def read_or_write_xkv_metas(run, plan, log=print):
    """The xkv stage's compiled output ``(level, deg)`` list (432 states, cache_cts order); must agree with the plan."""
    from . import encoder_runner
    metas = encoder_runner.stage_out_metas(run)
    if len(metas) != 432:
        raise RuntimeError(f"encoder xkv stage has {len(metas)} outputs; expected 432 = 12 layers x 36 states")
    path = os.path.join(str(plan), encoder_runner.XKV_METAS)
    old = None
    if os.path.exists(path):
        try:
            old = [tuple(int(x) for x in m) for m in json.load(open(path))]
        except Exception as e:
            raise RuntimeError(f"cannot read {path}: {e}")
    if old is not None and old != metas:
        diffs = [(i, old[i], metas[i]) for i in range(min(len(old), len(metas))) if old[i] != metas[i]][:8]
        raise RuntimeError(f"encoder compiled xkv metadata differs from {path} (first diffs {diffs}); the decoder "
                           f"plan was captured with the plan's xkv_metas -- re-capture/re-compile consistently")
    if old is None:
        with open(path, "w") as f:
            json.dump([list(m) for m in metas], f)
        log(f"[eval] wrote {path}: {len(metas)} xkv states, (level, deg) {sorted(set(metas))}")
    return [tuple(m) for m in metas]


class ServedHandler:
    """Adapter for ``serve_one``: it calls ``handler.manifest`` / ``handler.load`` / ``handler.run``.

    Our handlers keep the planned run (a ``VitPlannedPrefill`` / ``GenerateRun`` object, which has its own
    ``manifest``/``setup``/``token`` API) in ``self.run``, so they expose the served ``run`` step as
    ``run_phase`` and this adapter maps it onto the protocol's name."""

    def __init__(self, handler, log=print):
        self.handler, self.log = handler, log

    def manifest(self, hello):
        return self.handler.manifest(hello)

    def load(self, path):
        return self.handler.load(path)

    def run(self, h, blobs):
        return self.handler.run_phase(h, blobs)


class EncoderHandler:
    """Phase 1: prepare/compile the encoder, serve one client, export the xkv limbs into memory."""

    def __init__(self, a, work_dir, log=print):
        _ensure_perseus()
        from perseus import _pc
        from . import encoder_runner
        self.a, self.work_dir, self.log = a, work_dir, log
        self.plan = os.path.abspath(a.enc_plan)
        self.configs = resolve_configs_path(self.plan, a.enc_configs, "encoder", log)
        ns = argparse.Namespace(
            plan=self.plan, set=list(a.enc_set), configs=self.configs, device=a.device, fake=False,
            capture=None, structure_only=False, layers=None, profile=False, image=None, images=None, n=None,
            check=False, check_tol=0.01, pcmm_calib_in=None, pcmm_calib_out=None, pcmm_stamps_out=None,
            graphs=bool(a.enc_graphs), key_layout="packed", pt_rows=a.pt_rows, stc_cache=a.enc_stc_cache,
            check_meta=False, work_dir=os.path.join(work_dir, "setup"), compile_only=False, force=True, save=None)
        self.ns = ns
        t0 = time.time()
        self.model, self.inf, self.sess_twin = encoder_runner.setup(ns)
        self.setup_s = time.time() - t0
        log(f"[eval:enc] twin ready in {self.setup_s:.1f}s (configs {self.configs})")
        self.cfg = enc_config(self.plan, bool(a.enc_graphs))
        # the encoder env is exported now: check our pure form of plan_config against the canonical one
        from perseus.examples.bert.planned import plan_config as _plan_config
        _canon = _plan_config(self.plan, bool(a.enc_graphs))
        if _canon.to_json() != self.cfg.to_json():
            raise RuntimeError("encoder Config mismatch: replicated enc_config() != perseus.examples.bert.planned."
                               "plan_config() (upstream changed?)")
        # public placeholder rows for the recorded op stream: the client supplies the encrypted image rows.  Use the
        # public calibration image (same rows the plan's compile-only check used) when available; else zeros.
        img = getattr(a, "enc_twin_image", None) or CALIB_IMAGE_DEFAULT
        if img and os.path.exists(img):
            from . import encoder_runner as _er
            self.rows = np.asarray(_er.rows_for(img), dtype=np.float64)
            log(f"[eval:enc] placeholder rows: public calibration image {img} {self.rows.shape}")
        else:
            self.rows = np.zeros((W.T_VISUAL, W.DIM), dtype=np.float64)
            log("[eval:enc] placeholder rows: zeros (197x768); op stream depends on the token count only")
        self.keys = _pc.KeySource.generate([], conj=True, layout="packed")
        t0 = time.time()
        self.run = ServedVitPlannedPrefill.make(
            self.model, self.plan, self.cfg, self.keys, work_dir=os.path.join(work_dir, "run"),
            pt_rows=a.pt_rows, stc_cache=a.enc_stc_cache, log=log)
        self.run.prepare(self.rows)
        log(f"[eval:enc] recorded + compiled {len(self.run.progs)} stages in {time.time() - t0:.1f}s")
        self.xkv_metas = read_or_write_xkv_metas(self.run, self.plan, log)
        self.input_metas = stage_input_metas(self.run)
        self.n_inputs = len(self.input_metas)
        self.xkv_states = None
        self.loaded = False
        self.summary = {"plan": self.plan, "configs": self.configs, "chain": chain_of(self.cfg),
                        "n_stages": int(self.run.n_stages), "n_regs": int(self.run.n_regs),
                        "n_inputs": self.n_inputs, "input_metas": [list(m) for m in self.input_metas],
                        "xkv_metas": [list(m) for m in self.xkv_metas], "prepare_s": time.time() - t0,
                        "twin_setup_s": self.setup_s, "record_s": getattr(self.run, "record_s", None),
                        "compile_s": getattr(self.run, "compile_s", None)}
        log(f"[eval:enc] block-0 inputs {self.n_inputs} at {sorted(set(self.input_metas))}; xkv {len(self.xkv_metas)} "
            f"states at {sorted(set(self.xkv_metas))}")

    def manifest(self, hello):
        from perseus import _pc
        if hello.get("phase") != "encode":
            raise ValueError(f"encoder handler got hello phase {hello.get('phase')!r}")
        spec = _pc.Session.key_manifest(self.run.cfg, self.run.keys, **self.run.session_kwargs())
        specj = json.loads(spec)
        if hello.get("contract") is not None and specj["contract"] != hello["contract"]:
            raise ValueError(f"client plan contract {hello['contract']}, encoder plan {specj['contract']}")
        if hello.get("params_hash") is not None and specj["params_hash"] != hello["params_hash"]:
            raise ValueError(f"client chain {hello['params_hash']}, encoder plan {specj['params_hash']}")
        self.log(f"[eval:enc] manifest: {len(specj.get('keys', []))} switching keys, contract {specj['contract']}, "
                 f"chain {self.cfg['chain.preset']}")
        return {"spec": spec, "phase": "encode",
                "input": {"layout": "blocked", "n_inputs": self.n_inputs,
                          "metas": [list(m) for m in self.input_metas],
                          "rows": W.PAD_VISUAL, "keys": W.T_VISUAL, "t": 32, "nch": 1024},
                "n_stages": int(self.run.n_stages), "n_layers": int(self.model.n_layers),
                "n_states": len(self.xkv_metas), "xkv_metas": [list(m) for m in self.xkv_metas],
                "chain": chain_of(self.cfg), "has_secret": False, "fhe_has_secret": False}

    def load(self, path):
        if self.run is None:
            raise RuntimeError("encoder handler is closed")
        t0 = time.time()
        self.run.bundle = path
        self.run.setup(self.rows)
        self.loaded = True
        probe = assert_no_secret(self.run.sess, self.run.fhe, "encoder load")
        free_gb = None
        try:
            free_gb = round(self.run.fhe.mem_info()[0] / 2**30, 2)
        except Exception:
            pass
        self.summary.update({"load_s": time.time() - t0,
                             "session_s": self.run.sess.setup_seconds()[0],
                             "session_keygen_s": self.run.sess.setup_seconds()[1],
                             "setup_total_s": getattr(self.run, "setup_s", None),
                             "n_keys": int(self.run.sess.n_keys()),
                             "has_secret": bool(self.run.sess.has_secret),
                             "fhe_has_secret": bool(self.run.fhe.has_secret_key),
                             "free_gb": free_gb, "mem_report": self.run.sess.mem_report,
                             "secret_probe_load": probe})
        self.log(f"[eval:enc] bundle loaded + session setup in {time.time() - t0:.1f}s; "
                 f"has_secret={self.run.sess.has_secret} fhe_has_secret_key={self.run.fhe.has_secret_key}; "
                 f"no-secret probe: {probe}")
        return {"phase": "encode", "session_s": round(self.run.sess.setup_seconds()[0], 2),
                "session_keygen_s": round(self.run.sess.setup_seconds()[1], 2),
                "keys": int(self.run.sess.n_keys()), "has_secret": bool(self.run.sess.has_secret),
                "fhe_has_secret": bool(self.run.fhe.has_secret_key), "n_stages": int(self.run.n_stages),
                "n_states": len(self.xkv_metas), "chain": chain_of(self.cfg)}

    def run_phase(self, h, blobs):
        from perseus import _pc
        if self.run is None:
            raise RuntimeError("encoder handler is closed")
        if h.get("phase") != "encode":
            raise ValueError(f"encoder handler got run phase {h.get('phase')!r}")
        assert_no_secret(self.run.sess, self.run.fhe, "encoder before run")
        frames = list(blobs)
        if len(frames) != self.n_inputs:
            raise ValueError(f"{len(frames)} encoder input frames, expected {self.n_inputs}")
        t0 = time.time()
        cts = [_pc.import_ct(self.run.sess, f) for f in frames]
        prog_to_stage = {i: j for i, j in enumerate(self.run.in_pos[0])}
        for s, ct in enumerate(cts):
            if s not in prog_to_stage:
                raise RuntimeError(f"stage input {s} is not read by the compiled block-0 program")
            i = prog_to_stage[s]
            lv, dg = self.input_metas[s]
            if (int(ct.level), int(ct.deg)) != (lv, dg):
                raise ValueError(f"encoder input {s}: frame at (level, deg)=({ct.level}, {ct.deg}), "
                                 f"program expects ({lv}, {dg})")
        import_s = time.time() - t0
        probe = assert_no_secret(self.run.sess, self.run.fhe, "encoder after import", cts[0])
        assert_no_secret(self.run.sess, self.run.fhe, "encoder before forward")
        free0 = _free_gb(self.run.fhe)
        t0 = time.time()
        regs = self.run.run(x0=cts)
        self.run.fhe.device_sync()
        run_s = time.time() - t0
        t0 = time.time()
        raw, max_raw = [], 0
        for j, g in enumerate(regs):
            ct = self.run.ct(g)                 # copy: one at a time (the session's small ciphertext pool)
            x = dict(self.run.fhe.export_limbs(ct))
            del ct
            c0 = np.asarray(x["c0"])
            c1 = np.asarray(x["c1"])
            max_raw = max(max_raw, int(c0.max(initial=0)), int(c1.max(initial=0)))
            raw.append({"c0": c0, "c1": c1, "level": int(x["level"]), "noise_level": int(x["noise_level"]),
                        "noise_factor": float(x["noise_factor"])})
        # the n32 build's words are u32 (export_limbs hands u64); store u32 when every residue fits (half the
        # host memory), u64 otherwise -- uniformly, so import_limbs sees one dtype
        use_u32 = max_raw <= 0xFFFFFFFF
        states, limb_bytes = [], 0
        for st in raw:
            c0 = st["c0"].astype(np.uint32) if use_u32 else st["c0"]
            c1 = st["c1"].astype(np.uint32) if use_u32 else st["c1"]
            limb_bytes += int(c0.nbytes + c1.nbytes)
            states.append({"c0": c0, "c1": c1, "level": st["level"], "noise_level": st["noise_level"],
                           "noise_factor": st["noise_factor"]})
        del raw
        export_s = time.time() - t0
        if len(states) != 432:
            raise RuntimeError(f"encoder exported {len(states)} xkv states, expected 432")
        self.xkv_states = states
        assert_no_secret(self.run.sess, self.run.fhe, "encoder after export")
        free1 = _free_gb(self.run.fhe)
        levels = sorted(set(s["level"] for s in states))
        nlev = sorted(set(s["noise_level"] for s in states))
        meta = {"phase": "encode", "n_inputs": len(frames), "n_states": len(states),
                "import_s": round(import_s, 3), "run_s": round(run_s, 3), "export_s": round(export_s, 3),
                "server_s": round(run_s + export_s, 3), "limb_bytes": limb_bytes,
                "limb_dtype": "uint32" if use_u32 else "uint64", "limb_max_raw": max_raw,
                "limb_levels": levels, "noise_levels": nlev,
                "free_gb_before": free0, "free_gb_after": free1,
                "has_secret": bool(self.run.sess.has_secret), "fhe_has_secret": bool(self.run.fhe.has_secret_key),
                "secret_probe": probe}
        self.log(f"[eval:enc] encoder forward {run_s:.1f}s; exported {len(states)} xkv limbs in {export_s:.1f}s "
                 f"({limb_bytes / 2**30:.2f} GiB), levels {levels}, noise levels {nlev}; probe {probe}")
        self.summary.update(meta)
        return meta, []

    def close(self):
        for nm in ("run", "model", "sess_twin"):
            obj = getattr(self, nm, None)
            if obj is None:
                continue
            try:
                obj.close()
            except Exception as e:
                self.log(f"[eval:enc] close {nm}: {type(e).__name__}: {e}")
            setattr(self, nm, None)
        self.loaded = False


# ── decoder handler ───────────────────────────────────────────────────────────────────────────────────────────────

def dec_entry_from_plan(plan, explicit: str | None = None) -> tuple[int, int] | None:
    """The decoder's block-0 entry ``(level, deg)``: ``--dec-entry`` > ``PLAN_CMD.txt``'s ``BLOCKS_ENTRY_LEVEL``
    / ``BLOCKS_ENTRY_DEG`` recipe switches > None (fresh-encryption entry).  The twin must record block 0 at the
    same entry the decoder plan was captured with (``decoder_runner capture --entry`` / make_plan_cmd ``--entry``),
    so the compiled block-0 input metadata -- and the client's BOS frame -- land there."""
    if explicit:
        a, _, b = str(explicit).partition(":")
        if not b:
            raise SystemExit(f"--dec-entry {explicit!r}: expected LEVEL:DEG")
        return int(a), int(b)
    cmd = os.path.join(str(plan), "PLAN_CMD.txt")
    if os.path.exists(cmd):
        for line in open(cmd, encoding="utf-8"):
            if line.startswith("recipe="):
                lv = dg = None
                for t in line[len("recipe="):].split():
                    if t.startswith("BLOCKS_ENTRY_LEVEL="):
                        lv = int(t.split("=", 1)[1])
                    elif t.startswith("BLOCKS_ENTRY_DEG="):
                        dg = int(t.split("=", 1)[1])
                if lv is not None and dg is not None:
                    return lv, dg
    return None


def _load_calib_enc_out(a, dec_plan, log=print):
    """The public calibration encoder output for the decoder twin (never the user's image)."""
    path = a.calib_enc_out or os.path.join(str(dec_plan), "capture_enc_out.npy")
    if os.path.exists(path):
        x = np.asarray(np.load(path), dtype=np.float64)
        if x.shape != (W.T_VISUAL, W.DIM):
            raise RuntimeError(f"{path}: shape {x.shape}, expected ({W.T_VISUAL}, {W.DIM})")
        if not np.isfinite(x).all():
            raise RuntimeError(f"{path}: non-finite values")
        log(f"[eval:dec] twin encoder output: {path} ({x.shape})")
        return x, path
    img = a.calib_image or CALIB_IMAGE_DEFAULT
    if img and os.path.exists(img):
        log(f"[eval:dec] WARNING: {path} missing; computing the public calibration encoder output from {img}")
        from . import encoder_runner
        rows = encoder_runner.rows_for(img)
        _, enc_out = W.encoder_ref(W.VitGpt2Store("encoder"), rows)
        return np.asarray(enc_out, dtype=np.float64), f"computed from {img}"
    raise RuntimeError(f"no public calibration encoder output: expected {path} (or --calib-enc-out; the lead's "
                       f"build_plans.sh saves it). The evaluator must never read the client's image.")


class DecoderHandler:
    """Phase 2: prepare/compile the decoder, serve one client, run 16 fixed encrypted steps."""

    def __init__(self, a, work_dir, xkv_states, xkv_metas, log=print):
        _ensure_perseus()
        from perseus import _pc
        from perseus.examples.gpt2.run_generate import GenRecorder
        from . import decoder_runner
        self.a, self.work_dir, self.log = a, work_dir, log
        self.plan = os.path.abspath(a.dec_plan)
        self.configs = resolve_configs_path(self.plan, a.dec_configs, "decoder", log)
        self.xkv_metas = [tuple(int(x) for x in m) for m in xkv_metas]
        if len(xkv_states) != 432:
            raise RuntimeError(f"decoder handler got {len(xkv_states)} xkv limb states, expected 432")
        self.xkv_states = xkv_states
        self.cfg = dec_config(self.plan)
        self.entry = dec_entry_from_plan(self.plan, getattr(a, "dec_entry", None))
        t0 = time.time()
        self.model, self.inf = decoder_runner.build_fake_model(
            self.configs, entry=self.entry, runtime_plan=self.plan, sets=(), model_dir=a.model_dir)
        # the twin's cross caches: the public calibration encoder output, at the encoder plan's handed metadata
        self.model.cross_metas = list(self.xkv_metas)
        enc_out, enc_src = _load_calib_enc_out(a, self.plan, log)
        self.model.fill_plain(enc_out)
        self.n_fixed = sum(len(self.model.fixed_cache_keys(b)) for b in range(self.model.n_layers))
        if self.n_fixed != 432:
            raise RuntimeError(f"decoder twin has {self.n_fixed} fixed cross-cache states, expected 432")
        exp_metas = [(int(c.level), int(c.noise_deg)) for b in range(self.model.n_layers)
                     for c in self.model.xkv[b].cts(f"impl.b{b}.x")[0]]
        if exp_metas != self.xkv_metas:
            diffs = [(i, exp_metas[i], self.xkv_metas[i]) for i in range(432) if exp_metas[i] != self.xkv_metas[i]][:8]
            raise RuntimeError(f"decoder twin's cross-cache metadata differs from the encoder's xkv_metas (first "
                               f"diffs {diffs}); the decoder plan must be captured with --enc-plan")
        self.rows = [np.asarray(r, dtype=np.float64)
                     for r in generation.teacher_rows(self.model, [self.model.gen.eot] * W.MAX_NEW)]
        self.setup_s = time.time() - t0
        log(f"[eval:dec] twin ready in {self.setup_s:.1f}s; cross caches from {enc_src}; {self.n_fixed} fixed states "
            f"at {sorted(set(self.xkv_metas))}; configs {self.configs}")
        keys = _pc.KeySource.generate([], conj=True, layout="packed")
        self.keys = keys
        self.run = ServedGenerateRun.make(
            GenRecorder(self.model, self.model.n_layers), self.plan, self.cfg, keys,
            work_dir=os.path.join(work_dir, "run"), pt_rows=a.pt_rows, stc_cache=a.dec_stc_cache,
            pool=16 + self.n_fixed, log=log, dyn_rot=[1] + [-i for i in range(self.model.rt.dims.t)])
        t0 = time.time()
        self.run.prepare(self.rows, argmax=True)
        self.compile_s = time.time() - t0
        p0 = self.run.progs[self.run.labels[0]]
        self.bos_meta = (int(p0.inputs[0][1]), int(p0.inputs[0][2]))
        if self.entry is not None and self.bos_meta != tuple(self.entry):
            raise RuntimeError(f"decoder block-0 compiled input meta {self.bos_meta} != plan entry {tuple(self.entry)}; "
                               f"the plan was captured with a different entry (--dec-entry LEVEL:DEG)")
        self.loaded = False
        self.meta = {"plan": self.plan, "configs": self.configs, "chain": chain_of(self.cfg),
                     "n_layers": int(self.model.n_layers), "n_progs": len(self.run.progs),
                     "labels": list(self.run.labels), "n_fixed": self.n_fixed,
                     "xkv_metas": [list(m) for m in self.xkv_metas],
                     "twins": {"enc_out_src": enc_src, "calib_enc_out": enc_src if enc_src.startswith("computed") else os.path.abspath(enc_src)},
                     "bos_input_meta": list(self.bos_meta), "entry": list(self.entry) if self.entry else None,
                     "n_rows": len(self.rows), "twin_setup_s": self.setup_s, "prepare_s": self.compile_s,
                     "bootstraps": {lab: int(p.n_bootstraps) for lab, p in self.run.progs.items()}}
        log(f"[eval:dec] recorded + compiled {len(self.run.progs)} programs in {self.compile_s:.1f}s; BOS row at "
            f"(level, deg)={self.bos_meta}; fixed cross states {self.n_fixed}")

    def manifest(self, hello):
        if hello.get("phase") != "decode":
            raise ValueError(f"decoder handler got hello phase {hello.get('phase')!r}")
        spec = self.run.manifest()
        specj = json.loads(spec)
        if hello.get("contract") is not None and specj["contract"] != hello["contract"]:
            raise ValueError(f"client plan contract {hello['contract']}, decoder plan {specj['contract']}")
        if hello.get("params_hash") is not None and specj["params_hash"] != hello["params_hash"]:
            raise ValueError(f"client chain {hello['params_hash']}, decoder plan {specj['params_hash']}")
        self.log(f"[eval:dec] manifest: {len(specj.get('keys', []))} switching keys, contract {specj['contract']}, "
                 f"chain {self.cfg['chain.preset']}")
        return {"spec": spec, "phase": "decode",
                "input": {"layout": "token", "level": self.bos_meta[0], "deg": self.bos_meta[1]},
                "n_layers": int(self.model.n_layers), "n_fixed": self.n_fixed, "tokens": W.MAX_NEW,
                "n_states": len(self.xkv_metas), "xkv_metas": [list(m) for m in self.xkv_metas],
                "chain": chain_of(self.cfg), "has_secret": False, "fhe_has_secret": False}

    def load(self, path):
        from . import generation as G
        if self.run is None:
            raise RuntimeError("decoder handler is closed")
        t0 = time.time()
        self.run.bundle = path
        self.run.setup(self.rows, argmax=True)
        probe = assert_no_secret(self.run.sess, self.run.fhe, "decoder load")
        # import the encoder's 432 xkv cache states as this session's fixed cross caches
        per = len(self.xkv_states) // self.model.n_layers
        t1 = time.time()
        for b in range(self.model.n_layers):
            self.run.kv_first.pop(b, None)
            part = self.xkv_states[b * per:(b + 1) * per]
            self.run.give_kv(b, G.import_cts(self.run, self.model, b, part))
        import_s = time.time() - t1
        self.loaded = True
        probe_ct = next(iter(self.run.kv_first.get(0, {}).values()), None)
        probe2 = assert_no_secret(self.run.sess, self.run.fhe, "decoder after give_kv", probe_ct)
        self.xkv_states = None                    # host limbs are now the session's fixed states
        free_gb = None
        try:
            free_gb = round(self.run.fhe.mem_info()[0] / 2**30, 2)
        except Exception:
            pass
        self.meta.update({"load_s": time.time() - t0, "session_s": self.run.sess.setup_seconds()[0],
                          "session_keygen_s": self.run.sess.setup_seconds()[1],
                          "import_s": import_s, "n_keys": int(self.run.sess.n_keys()),
                          "has_secret": bool(self.run.sess.has_secret),
                          "fhe_has_secret": bool(self.run.fhe.has_secret_key),
                          "free_gb": free_gb, "mem_report": self.run.sess.mem_report,
                          "secret_probe_load": probe, "secret_probe_after_give_kv": probe2})
        self.log(f"[eval:dec] bundle loaded + session setup in {time.time() - t0:.1f}s; imported {self.n_fixed} cross "
                 f"states in {import_s:.1f}s; has_secret={self.run.sess.has_secret} "
                 f"fhe_has_secret_key={self.run.fhe.has_secret_key}; free {free_gb} GB")
        return {"phase": "decode", "session_s": round(self.run.sess.setup_seconds()[0], 2),
                "session_keygen_s": round(self.run.sess.setup_seconds()[1], 2),
                "import_s": round(import_s, 2), "keys": int(self.run.sess.n_keys()),
                "has_secret": bool(self.run.sess.has_secret), "fhe_has_secret": bool(self.run.fhe.has_secret_key),
                "n_fixed": self.n_fixed, "free_gb": free_gb, "n_progs": len(self.run.progs),
                "chain": chain_of(self.cfg)}

    def run_phase(self, h, blobs):
        from perseus import _pc
        from perseus.serve import export_frame
        r = self.run
        if r is None:
            raise RuntimeError("decoder handler is closed")
        if h.get("phase") != "decode":
            raise ValueError(f"decoder handler got run phase {h.get('phase')!r}")
        n = int(h.get("tokens", W.MAX_NEW))
        if not (1 <= n <= W.MAX_NEW):
            raise ValueError(f"tokens={n}: must be 1..{W.MAX_NEW}")
        if len(blobs) != 1:
            raise ValueError(f"{len(blobs)} blobs for the decoder run, expected the encrypted BOS row")
        assert_no_secret(r.sess, r.fhe, "decoder before run")
        t0 = time.time()
        bos = _pc.import_ct(r.sess, blobs[0])
        if (int(bos.level), int(bos.deg)) != self.bos_meta:
            raise ValueError(f"BOS frame at (level, deg)=({bos.level}, {bos.deg}), block 0 takes {self.bos_meta}")
        probe = assert_no_secret(r.sess, r.fhe, "decoder after BOS import", bos)
        r.inputs = [bos]                          # input_ct(0) pops it; later tokens enter via the feedback entry
        import_s = time.time() - t0

        free0 = _free_gb(r.fhe)

        def step_forward(pos, entry=None, variant=None):
            t = time.time()
            reg, rec = r.token(pos, self.rows, argmax=True, entry=entry, variant=variant)
            r.fhe.device_sync()
            lg = export_frame(r.sess, r.ct(reg))
            fwd = time.time() - t
            t = time.time()
            z = export_frame(r.sess, r.ct(r.argmax(pos)), bound=Z_BOUND)
            r.fhe.device_sync()
            am = time.time() - t
            return lg, z, fwd, am, rec

        frames, fwd_s, argmax_s, feedback_s, token_recs = [], [], [], [], []
        t_fb0 = time.time()
        lg, z, fwd, am, rec = step_forward(0)
        frames += [lg, z]
        fwd_s.append(fwd)
        argmax_s.append(am)
        token_recs.append(rec)
        for j in range(1, n):
            t_fb = time.time()
            x = r.feedback(j - 1)                 # token j-1's CutMax z -> position j's embedding (encrypted)
            r.fhe.device_sync()
            fb = time.time() - t_fb
            feedback_s.append(fb)
            lg, z, fwd, am, rec = step_forward(j, entry=x, variant=r.FB_VARIANT)
            frames += [lg, z]
            fwd_s.append(fwd)
            argmax_s.append(am)
            token_recs.append(rec)
        assert_no_secret(r.sess, r.fhe, "decoder after run")
        free1 = _free_gb(r.fhe)
        server_s = [fwd_s[j] + argmax_s[j] + (feedback_s[j - 1] if j > 0 else 0.0) for j in range(n)]
        self.meta.update({"n_tokens": n, "fwd_s": fwd_s, "argmax_s": argmax_s, "feedback_s": feedback_s,
                          "server_s": server_s, "run_import_s": import_s, "frames": len(frames),
                          "free_gb_before": free0, "free_gb_after": free1, "secret_probe_run": probe})
        self.log(f"[eval:dec] {n} steps: fwd median {np.median(fwd_s):.2f}s, argmax median "
                 f"{np.median(argmax_s):.2f}s, feedback median "
                 f"{(np.median(feedback_s) if feedback_s else 0.0):.2f}s; {len(frames)} frames exported")
        meta = {"phase": "decode", "tokens": n, "frames": len(frames), "import_s": round(import_s, 3),
                "fwd_s": fwd_s, "argmax_s": argmax_s, "feedback_s": feedback_s, "server_s": server_s,
                "token_recs": [{k: (v if isinstance(v, (int, float, str)) else None) for k, v in rec.items()}
                               for rec in token_recs],
                "has_secret": bool(r.sess.has_secret), "fhe_has_secret": bool(r.fhe.has_secret_key),
                "secret_probe_run": probe, "secret_probe": probe}
        return meta, frames

    def close(self):
        for nm in ("run", "model"):
            obj = getattr(self, nm, None)
            if obj is None:
                continue
            try:
                obj.close()
            except Exception as e:
                self.log(f"[eval:dec] close {nm}: {type(e).__name__}: {e}")
            setattr(self, nm, None)
        self.loaded = False


class ServedGenerateRun:
    """Factory for a ``GenerateRun`` on the client's bundle: block 0's token 0 input is the client's frame."""

    @staticmethod
    def make(recorder, plan_dir, config, keys, *, work_dir, log=print, **kw):
        _ensure_perseus()
        from perseus.examples.gpt2.run_generate import GenerateRun

        class Served(GenerateRun):
            bundle = None
            inputs = None

            def manifest(self):
                from perseus import _pc
                return _pc.Session.key_manifest(self.cfg, self.keys, **self.session_kwargs())

            def open_session(self, kw_inner):
                from perseus import _pc
                return _pc.Session.from_bundle(self.cfg, self.keys, self.bundle, **kw_inner)

            def input_ct(self, t, rows, p):
                """Token 0: the client's encrypted BOS row (the only plaintext input); later tokens enter via
                ``entry`` (the encrypted feedback embedding), so ``input_ct`` is never called for t > 0."""
                if t != 0 or not self.inputs:
                    raise RuntimeError(f"token {t}: no client input frame (the BOS frame is for token 0 only; later "
                                       f"tokens enter block 0 through the feedback entry)")
                x = self.inputs.pop(0)
                lv, dg = int(p.inputs[0][1]), int(p.inputs[0][2])
                if (int(x.level), int(x.deg)) != (lv, dg):
                    raise ValueError(f"token 0: BOS frame at (level, deg)=({x.level}, {x.deg}), block 0 takes "
                                     f"({lv}, {dg})")
                return x

        return Served(recorder, plan_dir, config, keys, work_dir=work_dir, log=log, **kw)


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enc-plan", default=ENC_PLAN_DEFAULT)
    ap.add_argument("--dec-plan", default=DEC_PLAN_DEFAULT)
    ap.add_argument("--enc-configs", default=None)
    ap.add_argument("--dec-configs", default=None)
    ap.add_argument("--run-dir", default=None, help="run directory: default addresses/work dir/out under it")
    ap.add_argument("--addr-enc", default=None, help="encoder phase listen address (Unix path or host:port)")
    ap.add_argument("--addr-dec", default=None, help="decoder phase listen address (Unix path or host:port)")
    ap.add_argument("--work-dir", default=None, help="evaluator work dir (private)")
    ap.add_argument("--out", default=None, help="sanitized evaluator JSON summary path")
    ap.add_argument("--device", type=int, default=None, help="GPU index (default: first of CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--pt-rows", type=int, default=28)
    ap.add_argument("--enc-stc-cache", type=int, default=16)
    ap.add_argument("--dec-stc-cache", type=int, default=8)
    ap.add_argument("--model-dir", default=None, help="official model dir (default: VITGPT2_MODEL_DIR / server path)")
    ap.add_argument("--dec-entry", default=None, metavar="LEVEL:DEG",
                    help="decoder block-0 entry for every token (default: the plan's BLOCKS_ENTRY_LEVEL/DEG recipe)")
    ap.add_argument("--calib-enc-out", default=None,
                    help="public calibration encoder output (197,768) for the decoder twin (default: plan dir)")
    ap.add_argument("--calib-image", default=None,
                    help="fallback public calibration image if capture_enc_out.npy is missing")
    ap.add_argument("--enc-twin-image", default=None,
                    help="public image whose rows the encoder twin records (default: the calibration airplane; the "
                         "op stream depends on the token count only, never on the client's image)")
    ap.add_argument("--enc-graphs", action="store_true", help="encode with CUDA-graph replay (must match the client)")
    ap.add_argument("--enc-set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true", help="run on a GPU other processes use")
    ap.add_argument("--no-gpu-check", action="store_true", help="skip the GPU-busy check")
    return ap


def finish_args(ap, a):
    """Default the addresses / work dir / output under ``--run-dir``."""
    if a.run_dir:
        a.run_dir = os.path.abspath(a.run_dir)
        a.addr_enc = a.addr_enc or os.path.join(a.run_dir, "e.sock")
        a.addr_dec = a.addr_dec or os.path.join(a.run_dir, "d.sock")
        a.work_dir = a.work_dir or os.path.join(a.run_dir, "evaluator")
        a.out = a.out or os.path.join(a.run_dir, "evaluator_result.json")
    if not a.addr_enc or not a.addr_dec:
        ap.error("pass --run-dir or both --addr-enc and --addr-dec")
    if not a.work_dir:
        a.work_dir = os.path.join(W.WORK_DEFAULT, "tmp", f"vitgpt2_evaluator_{os.getpid()}")
    return a


def _gpu_gate(a, log):
    if a.no_gpu_check:
        return
    try:
        from perseus.examples.gpt2.run_decode import gpu_busy
        busy = gpu_busy(a.device)
    except Exception as e:
        log(f"[eval] WARNING: GPU busy check failed ({type(e).__name__}: {e}); continuing")
        return
    if busy and not a.force:
        raise SystemExit(f"GPU has other processes: {busy}; refusing (use --force or coordinate). "
                         f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    if busy:
        log(f"[eval] WARNING: GPU busy with {busy}; --force given")


def main(argv=None):
    log = lambda *x: print(*x, flush=True)
    ap = build_parser()
    a = finish_args(ap, ap.parse_args(argv))
    _ensure_perseus()
    from perseus._paths import resolve
    from perseus.serve import private_dir
    from perseus.serve.server import serve_one

    launch_env = dict(os.environ)
    run_dir = a.run_dir or os.path.dirname(os.path.abspath(a.work_dir))
    os.makedirs(run_dir, exist_ok=True)
    a.enc_plan, a.dec_plan = resolve(a.enc_plan), resolve(a.dec_plan)
    for kind, plan in (("encoder", a.enc_plan), ("decoder", a.dec_plan)):
        if not os.path.isdir(plan) or not os.path.isfile(os.path.join(plan, "block_0_placement.json")):
            raise SystemExit(f"{kind} plan dir not ready: {plan} (need block_0_placement.json ..; wait for build_plans)")
    if not os.path.isfile(os.path.join(a.dec_plan, "block_0_feedback_placement.json")):
        raise SystemExit(f"decoder plan not ready: {a.dec_plan}/block_0_feedback_placement.json missing")
    work_dir = private_dir(os.path.abspath(a.work_dir))
    os.makedirs(os.path.join(work_dir, "enc"), exist_ok=True)
    os.makedirs(os.path.join(work_dir, "dec"), exist_ok=True)

    # the chain must be shared: the encoder's limbs are imported into the decoder's session
    e_chain, d_chain = chain_of(enc_config(a.enc_plan, a.enc_graphs)), chain_of(dec_config(a.dec_plan))
    if e_chain != d_chain:
        raise SystemExit(f"plan chain mismatch: encoder {e_chain}, decoder {d_chain}; limb hand-off needs one chain")

    _gpu_gate(a, log)
    t_start = time.time()
    summary = {"mode": "evaluator-two-phase", "run_dir": run_dir, "enc_plan": a.enc_plan, "dec_plan": a.dec_plan,
               "chain": {"encoder": e_chain, "decoder": d_chain},
               "checks": {}, "pass": False}

    # ── phase 1: encoder ──
    log(f"[eval] phase 1: encoder plan {a.enc_plan}")
    enc = EncoderHandler(a, os.path.join(work_dir, "enc"), log)
    try:
        st1 = serve_one(a.addr_enc, ServedHandler(enc, log), os.path.join(work_dir, "enc", "server"), log=log)
        log(f"[eval] encoder phase done: transport {st1}")
    except Exception:
        traceback.print_exc()
        enc.close()
        raise
    summary["encoder"] = dict(enc.summary)
    summary["encoder"]["transport"] = st1
    xkv_states, xkv_metas = enc.xkv_states, enc.xkv_metas
    enc.close()
    del enc
    gc.collect()
    if not xkv_states:
        raise SystemExit("encoder phase exported no xkv states (did the client complete phase 1?)")
    log(f"[eval] encoder session closed; holding {len(xkv_states)} xkv limb states "
        f"({sum(s['c0'].nbytes + s['c1'].nbytes for s in xkv_states) / 2**30:.2f} GiB host)")

    # fresh modules/env for the decoder phase (as its own process would have)
    os.environ.clear()
    os.environ.update(launch_env)
    purge_perseus(log)
    _ensure_perseus()

    # ── phase 2: decoder ──
    log(f"[eval] phase 2: decoder plan {a.dec_plan}")
    dec = DecoderHandler(a, os.path.join(work_dir, "dec"), xkv_states, xkv_metas, log)
    del xkv_states
    gc.collect()
    try:
        st2 = serve_one(a.addr_dec, ServedHandler(dec, log), os.path.join(work_dir, "dec", "server"), log=log)
        log(f"[eval] decoder phase done: transport {st2}")
    except Exception:
        traceback.print_exc()
        dec.close()
        raise
    summary["decoder"] = dict(dec.meta)
    summary["decoder"]["transport"] = st2
    dec.close()
    del dec
    gc.collect()

    # ── contract / isolation checks ──
    try:
        import resource
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        peak_rss_mb = None
    enc_s, dec_s = summary["encoder"], summary["decoder"]

    def refused(x):
        return isinstance(x, str) and x.startswith("refused")

    c = {
        "chain_shared": e_chain == d_chain,
        "encoder_no_secret": (enc_s.get("has_secret") is False and enc_s.get("fhe_has_secret") is False
                              and refused(enc_s.get("secret_probe"))
                              and enc_s.get("secret_probe_load") in (None, "not-probed", "refused: session holds no secret")),
        "decoder_no_secret": (dec_s.get("has_secret") is False and dec_s.get("fhe_has_secret") is False
                              and refused(dec_s.get("secret_probe_after_give_kv"))
                              and refused(dec_s.get("secret_probe_run") or dec_s.get("secret_probe"))
                              and dec_s.get("secret_probe_load") in (None, "not-probed", "refused: session holds no secret")),
        "xkv_states_432": enc_s.get("n_states") == 432 and dec_s.get("n_fixed") == 432,
        "xkv_metas_match": enc_s.get("xkv_metas") == dec_s.get("xkv_metas") and len(enc_s.get("xkv_metas") or []) == 432,
        "input_meta_contract": (enc_s.get("n_inputs") == 4
                                and len(enc_s.get("input_metas") or []) == 4
                                and all(isinstance(m, (list, tuple)) and len(m) == 2
                                        for m in enc_s.get("input_metas") or [])),
        "decoder_frames": dec_s.get("frames") == 2 * int(dec_s.get("n_tokens", 0)),
        "decoder_steps": int(dec_s.get("n_tokens", 0)) >= 1,
    }
    summary["checks"] = c
    summary["pass"] = bool(all(c.values()))
    summary["timings"] = {
        "total_s": time.time() - t_start,
        "encoder_prepare_s": enc_s.get("prepare_s"), "decoder_prepare_s": dec_s.get("prepare_s"),
        "encoder_run_s": enc_s.get("run_s"), "encoder_export_s": enc_s.get("export_s"),
        "decoder_import_s": dec_s.get("import_s"), "decoder_fwd_s": dec_s.get("fwd_s"),
        "decoder_argmax_s": dec_s.get("argmax_s"), "decoder_feedback_s": dec_s.get("feedback_s"),
        "decoder_server_s": dec_s.get("server_s"),
    }
    summary["resources"] = {"host_peak_rss_mb": peak_rss_mb,
                            "encoder_free_gb": enc_s.get("free_gb"),
                            "decoder_free_gb": dec_s.get("free_gb")}
    # sanitize: drop bulky/irrelevant internals from the saved summary
    summary["encoder"].pop("xkv_metas", None)
    summary["decoder"].pop("xkv_metas", None)
    summary["decoder"].pop("mem_report", None)
    summary["encoder"].pop("mem_report", None)
    if a.out:
        p = os.path.abspath(a.out)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, default=float)
        log(f"[eval] wrote {p}")
    log(f"[eval] SUMMARY pass={summary['pass']} checks={c} total={time.time() - t_start:.0f}s")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
