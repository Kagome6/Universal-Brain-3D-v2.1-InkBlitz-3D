# -*- coding: utf-8 -*-
"""
universal_brain_3d_core.py — Domain-Agnostic 3D Functionalist Cognitive Engine (v2.4.0)
=======================================================================================
Closed-Loop Asynchronous Whole-Brain Architecture for Partially Observable 3D Environments
(`InkBlitz 3D` Paint-Territory & BlitzCore Escort Arena / Built-in Headless 3D Tactical Arena).

Established Closed-Loop Mechanisms in v2.3.0:
  1. 4-Layer Dynamic Allocentric Cognitive Field Map (`MultiLayerCognitiveFieldMap3D`):
     48x48 spatial memory tracking (`occ` obstacle belief, `surface` turf valence with epistemic decay
     toward `0.0` when unobserved, `elev` 3D height/cover, and `visit` freshness), coupled with
     stationary-landmark-only EKF-SLAM and mid-episode respawn re-anchoring (`flags |= 16`).
  2. Decoupled 6-DoF Locomotion vs. Ballistic Lead-Aim & Basal Ganglia Timing Gate:
     Separates body movement (`[0:3]`) from independent 3D aim (`[3:5]`, `Cerebellar3DKinematicPredictorV2`),
     gated by a 60Hz `STN-SNr` hyperdirect brake with active-escape survival veto exemption.
  3. 3-Head Multi-Step (`horizon=3`) Categorical RSSM & Counterfactual Exposure De-Confounding:
     Predicts `(pred_rew, pred_surv, pred_adv)` over 8 candidate trajectories using 4-step contiguous
     chunk BPTT, counterfactual open-space freeze de-confounding (`cf_loss`), and live `UBWM` (904B)
     visual/depth prediction telemetry.
  4. Metastable GNWT Ignition & Bidirectional `GWT <-> Perception / Hippocampus` Loop:
     5-specialist `ActiveGWTWorkspace3D` `[P, I, W, M, S]` stabilized against monopoly lock-in via
     short-term synaptic adaptation (`hab_trace`) and phasic novelty salience, feeding closed `t-1 -> t`
     thalamocortical (`z_td`), object-slot query (`td_slot_prior`), and hippocampal epistemic vigilance
     signals without corrupting honest POMDP physical maps.
  5. Higher-Order Self-Model & Lagged Causal Information Geometry (`Phi_G`):
     `CoarseSelfModel3D` (`self_surprise` 4-way feedback into ignition threshold, strategic horizon,
     STN arbitration, and exploration temperature) paired with Oizumi, Tsuchiya, & Amari (2016)
     lagged causal transition disconnection `Phi_G` across all 15 bipartitions (streaming the live MIP
     cut mask via `UBNT`).
  6. Plan-A Motor-Isolated Inner Speech & 1-GPU Parallel PBT + Sleep Consolidation (`S-1..S-4`):
     `EndogenousBrocaWernickeCortex` grounded via foreground-vs-background MIL-InfoNCE with strictly
     zero motor interference by default (`max|Q_on - Q_off| == 0.0`), plus single-GPU `PopGPUServer`
     competitive self-play (PFSP + Elo) and 4-phase offline sleep consolidation (`S-1` NREM replay,
     `S-2` REM counterfactual rollout, `S-3` synaptic downscaling, `S-4` schema distillation).

7-Process Lock-Free Asynchronous Architecture (Strict `Barrier 1`: ONLY Process #2 imports `torch`):
  1. WorldBridgeProcess    (60 Hz, Zero-GPU): Unity `UB3D`/`UBMC` TCP_NODELAY OR `StandaloneTactical3DArena`.
  2. GPUInferenceProcess   (Batched RPC)    : Exclusive owner of PyTorch CUDA models & Sleep S-1..S-4.
  3. SpatialTimingProcess  (60 Hz, Zero-GPU): 3D FCC MEC Grid + HD Ring + Landmark EKF-SLAM + 4-Layer Turf/Elev
                                              Map + Cerebellar Lead-Aim + Basal Ganglia STN-SNr Timing Gate.
  4. System1ReflexProcess  (24 Hz, Zero-GPU): Fast TT-D3QN reflex evaluation + continuous speed/dive modulation.
  5. ConsciousGWTProcess   (10 Hz, Zero-GPU): Metastable 5-Specialist ActiveGWT + Oizumi-2016 Causal Phi_G +
                                              3-Head RSSM Survival Shield + Active Escape Exemption + RVQ Symbols.
  6. LanguageCortexProcess (Event, Zero-GPU): Read-only grounded inner speech + optional strategic analyst.
  7. TelemetryConsoleProc  (15 Hz, Zero-GPU): Live UBNT/UBNC/UBND/UBWM telemetry server & CRC/Barrier-1 auditor.

Future Research Roadmap (2027+ — Selective WBRA & Biophysical Refinement):
  - Selective integration of Whole Brain Reference Architecture (WBRA) circuit motifs (e.g., explicit
    CA3-CA1 episodic indexing, Pulvinar/TRN precision routing, multi-neuromodulator gain) via non-breaking
    Shadow (`Plan-A`) -> Zero-Gate grafting while retaining analytic 60Hz kinematics where advantageous.
  - Controlled evaluation of indirect prefrontal goal-mode modulation (`Plan-B`) and progressive
    exploration of local-plasticity / continuous-time circuit implementations.

Quick Start:
  python universal_brain_3d_core.py --mode verify_all
  python universal_brain_3d_core.py --mode play --env builtin_3d --task-profile turf_objective
  python universal_brain_3d_core.py --mode play --env unity_tcp --port 50055 --task-profile turf_objective

 Author: Alpha496 (Independent Researcher)
License: GNU General Public License v3.0 (GPL-3.0)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
_PERIPH_MODULES_DIR = os.path.join(_CORE_DIR, "周辺モジュール")
if os.path.isdir(_PERIPH_MODULES_DIR) and _PERIPH_MODULES_DIR not in sys.path:
    sys.path.append(_PERIPH_MODULES_DIR)

# Re-export 100% of public & semi-private symbols for drop-in compatibility with
# `UniversalArenaCoordinator3D.cs`, `arena_pbt_trainer.py`, `strategy_knowledge_engine.py`,
# and `companion_voice_io.py` while strictly preserving `Barrier 1` (`"torch" not in sys.modules`)!
from task_profiles_3d import *
from brain3d_config_ipc import *
from brain3d_config_ipc import (
    _clamp_utf8_bytes,
    _encode_learning_ctrl_atom,
    _encode_sleep_status_atom,
    _ensure_win_k32,
    _ignore_sigint_in_worker,
    _read_runtime_guard_tripped,
    _read_runtime_learning_flags,
    _read_sleep_status_atom,
    _recv_exact,
    _recv_ub3d_packet,
    _resolve_active_fovea_patch,
    _resolve_active_ventral_patch,
    _sendall_nonblocking_safe,
)
from brain3d_arena_env import (
    StandaloneTactical3DArena,
    run_world_bridge_process,
)
from brain3d_spatial_timing import (
    BasalGanglia3DTimingEngineV2,
    Cerebellar3DKinematicPredictorV2,
    DopamineSNcTimingPlasticity3D,
    EntorhinalHippocampal3DEngineV2,
    MultiLayerCognitiveFieldMap3D,
    compute_universal_memory_compass,
    propose_universal_3d_candidates,
    run_spatial_timing_3d_process,
)
from brain3d_neural_engine import (
    BrainRPCClient,
    OnlineProtoSymbolRVQ3D,
    PrioritizedReplayRingBuffer,
    WholeBrainNeuralEngineWrapper,
    _extract_candidate_compass_features_np,
    run_gpu_inference_3d_process,
)
from brain3d_cognitive_procs import (
    ActionStagnationHomeostasis3D,
    AdaptiveExplorationScheduler3D,
    _FIVE_MODULE_BIPARTITIONS,
    _query_ollama_coach_nonblocking,
    compute_gene_modulated_mip_and_fr,
    compute_oizumi_phi_g_2016,
    evaluate_gwt_safety_shield_state,
    extract_5module_activity_vec,
    run_conscious_gwt_3d_process,
    run_language_cortex_3d_process,
    run_system1_reflex_3d_process,
    run_telemetry_console_3d_process,
    select_policy_candidate,
)


def build_pytorch_brain_models(torch_mod: Any = None, cfg: Optional[Brain3DConfig] = None) -> Dict[str, Any]:
    """Barrier-1-safe lazy facade delegating to `brain3d_torch_models.build_pytorch_brain_models`."""
    from brain3d_torch_models import build_pytorch_brain_models as _build

    return _build(torch_mod, cfg)


def run_universal_brain_3d_orchestrator(
    cfg: Brain3DConfig,
    env_backend: str = "builtin_3d",
    duration_sec: float = 10.0,
    max_episodes: int = 0,
    parent_pid: int = 0,
    watch_stdin: bool = False,
) -> Dict[str, Any]:
    """
    Launch and supervise all 7 asynchronous brain processes with strict `Barrier 1` isolation
    and guaranteed SharedMemory cleanup.
    """
    if "torch" in sys.modules:
        raise RuntimeError("Barrier 1 violation: Parent orchestrator must NEVER import torch!")

    if cfg.load_weights_path:
        meta = load_checkpoint_contract_meta(cfg.load_weights_path)
        if "genes" in meta:
            apply_checkpoint_genes_to_cfg(cfg, meta["genes"])
        if "scaffold_prior_scale" in meta and ("genes" not in meta or "scaffold_prior_scale" not in meta.get("genes", {})):
            cfg.scaffold_prior_scale = float(np.clip(float(meta["scaffold_prior_scale"]), 0.0, 1.0))
    if str(cfg.policy_mode) == "pure_neural" and (not bool(cfg.enable_learning)):
        # Pure-neural inference mode must never inherit a stale scaffold prior from default CLI flags or legacy checkpoints
        cfg.scaffold_prior_scale = 0.0

    ctx = mp.get_context("spawn")
    uid = f"B3D2_{os.getpid()}_{int(time.perf_counter_ns() & 0xFFFFF)}"

    world_bus = SharedSingleRegionBus(f"{uid}_W", WORLD3D_DTYPE, create=True)
    spatial_bus = SharedSingleRegionBus(f"{uid}_S", SPATIAL3D_DTYPE, create=True)
    timing_bus = SharedSingleRegionBus(f"{uid}_T", TIMING3D_DTYPE, create=True)
    cog_bus = SharedSingleRegionBus(f"{uid}_C", COGNITIVE3D_DTYPE, create=True)
    lang_bus = SharedSingleRegionBus(f"{uid}_L", LANGUAGE3D_DTYPE, create=True)
    intent_bus = SharedMultiChannelIntent3DBus(f"{uid}_I", create=True)

    use_stereo = (env_backend == "unity_tcp") or (cfg.visual_mode != VISUAL_MODE_RAYCAST)
    ret_bus = SharedSingleRegionBus(f"{uid}_R", RETINAL3D_DTYPE, create=True) if use_stereo else None
    vc_bus = SharedSingleRegionBus(f"{uid}_V", VISION_CORTEX3D_DTYPE, create=True) if use_stereo else None
    fmap_bus = SharedSingleRegionBus(f"{uid}_FM", FIELD_MAP3D_DTYPE, create=True) if bool(getattr(cfg, "export_field_maps_to_shm", False)) else None

    stop_ev = ctx.Event()
    abort_save_ev = ctx.Event()
    gwt_wake_ev = ctx.Event()
    lang_wake_ev = ctx.Event()

    req_q = ctx.Queue(maxsize=128)
    resp_q_s1 = ctx.Queue(maxsize=32)
    resp_q_gwt = ctx.Queue(maxsize=32)
    resp_q_lang = ctx.Queue(maxsize=32)
    resp_q_orch = ctx.Queue(maxsize=16)
    resp_map = {1: resp_q_s1, 2: resp_q_gwt, 3: resp_q_lang, 9: resp_q_orch}

    start_parent_and_stdin_watchdog(
        parent_pid,
        lambda: (stop_ev.set(), gwt_wake_ev.set(), lang_wake_ev.set()),
        watch_stdin=watch_stdin,
        on_emergency_abort=lambda: abort_save_ev.set(),
    )

    procs: List[Tuple[str, Any, Any]] = []
    specs = [
        ("GPUInference", run_gpu_inference_3d_process, (cfg, req_q, resp_map, stop_ev), {"retinal_shm_name": ret_bus.name if ret_bus else "", "vision_cortex_shm_name": vc_bus.name if vc_bus else "", "abort_save_event": abort_save_ev, "cog_shm_name": cog_bus.name}),
        ("WorldBridge", run_world_bridge_process, (cfg, env_backend, world_bus.name, spatial_bus.name, timing_bus.name, cog_bus.name, lang_bus.name, intent_bus.name, stop_ev), {"gwt_wake_event": gwt_wake_ev, "retinal_shm_name": ret_bus.name if ret_bus else ""}),
        ("SpatialTiming", run_spatial_timing_3d_process, (cfg, world_bus.name, spatial_bus.name, timing_bus.name, cog_bus.name, lang_bus.name, intent_bus.name, stop_ev), {"vision_cortex_shm_name": vc_bus.name if vc_bus else "", "field_map_shm_name": fmap_bus.name if fmap_bus else ""}),
        ("System1Reflex", run_system1_reflex_3d_process, (cfg, req_q, resp_q_s1, world_bus.name, spatial_bus.name, timing_bus.name, cog_bus.name, intent_bus.name, stop_ev), {"vision_cortex_shm_name": vc_bus.name if vc_bus else ""}),
        ("ConsciousGWT", run_conscious_gwt_3d_process, (cfg, req_q, resp_q_gwt, world_bus.name, spatial_bus.name, timing_bus.name, cog_bus.name, lang_bus.name, intent_bus.name, stop_ev), {"gwt_wake_event": gwt_wake_ev, "lang_wake_event": lang_wake_ev, "vision_cortex_shm_name": vc_bus.name if vc_bus else ""}),
        ("LanguageCortex", run_language_cortex_3d_process, (cfg, req_q, resp_q_lang, world_bus.name, spatial_bus.name, cog_bus.name, lang_bus.name, stop_ev), {"lang_wake_event": lang_wake_ev}),
        ("TelemetryUX", run_telemetry_console_3d_process, (cfg, world_bus.name, spatial_bus.name, timing_bus.name, cog_bus.name, lang_bus.name, stop_ev), {"vision_cortex_shm_name": vc_bus.name if vc_bus else ""}),
    ]

    summary: Dict[str, Any] = {"ok": False}
    try:
        for name, fn, args_t, kwargs_d in specs:
            if stop_ev.is_set():
                break
            r_ev = ctx.Event()
            full_args = (*args_t, r_ev)
            p = ctx.Process(target=fn, args=full_args, kwargs=kwargs_d, name=name, daemon=False)
            p.start()
            procs.append((name, p, r_ev))

        for name, p, r_ev in procs:
            t_wait0 = time.perf_counter()
            while not r_ev.wait(timeout=0.10):
                if stop_ev.is_set():
                    break
                if (time.perf_counter() - t_wait0) >= 25.0:
                    raise RuntimeError(f"Subprocess {name} failed to signal ready within 25s!")
            if stop_ev.is_set():
                break

        barrier_info: Dict[str, Any] = {}
        if not stop_ev.is_set():
            orch_rpc = BrainRPCClient(client_id=9, req_queue=req_q, resp_queue=resp_q_orch, stop_event=stop_ev)
            barrier_info = orch_rpc.call("check_barrier", {}, timeout=5.0) or {}

        t_start = time.perf_counter()
        episodes_completed = 0
        last_ep_seen = 0
        peak_friendly_turf = 0.0
        peak_score = -1e9

        while not stop_ev.is_set():
            if duration_sec > 0.0 and (time.perf_counter() - t_start) >= duration_sec:
                break
            if any(not p.is_alive() for _, p, _ in procs):
                break

            w_rec, _ = world_bus.read_latest()
            sp_rec, _ = spatial_bus.read_latest()
            if w_rec is not None:
                ep_now = int(w_rec["episode_id"])
                if last_ep_seen == 0:
                    last_ep_seen = ep_now
                elif ep_now > last_ep_seen:
                    episodes_completed += (ep_now - last_ep_seen)
                    last_ep_seen = ep_now
                peak_score = max(peak_score, float(w_rec["cumulative_score"]))
                if max_episodes > 0 and episodes_completed >= max_episodes:
                    break
            if sp_rec is not None:
                peak_friendly_turf = max(peak_friendly_turf, float(sp_rec["friendly_turf_ratio"]))

            time.sleep(0.05)

        w_fin, _ = world_bus.read_latest()
        sp_fin, _ = spatial_bus.read_latest()
        tim_fin, _ = timing_bus.read_latest()
        cog_fin, _ = cog_bus.read_latest()
        lng_fin, _ = lang_bus.read_latest()

        crc_errs = (
            world_bus.crc_mismatches + spatial_bus.crc_mismatches + timing_bus.crc_mismatches
            + cog_bus.crc_mismatches + lang_bus.crc_mismatches + intent_bus.crc_mismatches
            + (ret_bus.crc_mismatches if ret_bus else 0) + (vc_bus.crc_mismatches if vc_bus else 0)
            + (fmap_bus.crc_mismatches if fmap_bus else 0)
        )

        summary = {
            "ok": True,
            "barrier1_parent_zero_torch": ("torch" not in sys.modules),
            "barrier1_gpu_info": barrier_info,
            "crc_mismatches": int(crc_errs),
            "physics_ticks": int(w_fin["physics_tick"]) if w_fin is not None else 0,
            "episodes_seen": int(w_fin["episode_id"]) if w_fin is not None else 0,
            "peak_score": float(peak_score if peak_score > -1e8 else 0.0),
            "peak_friendly_turf_ratio": float(peak_friendly_turf),
            "loop_closures_total": int(sp_fin["loop_closures_total"]) if sp_fin is not None else 0,
            "sleep_cycle_count": int(cog_fin["sleep_cycle_count"]) if cog_fin is not None else 0,
            "phi_geometric_bits": float(cog_fin["phi_geometric_bits"]) if cog_fin is not None else 0.0,
            "ignition": float(cog_fin["ignition"]) if cog_fin is not None else 0.0,
            "cog_slot_ctx_norm": float(np.linalg.norm(cog_fin["slot_ctx64"])) if cog_fin is not None else 0.0,
            "cog_proto_embed_norm": float(np.linalg.norm(cog_fin["proto_embed"])) if cog_fin is not None else 0.0,
            "holds_triggered": int(tim_fin["holds_triggered"]) if tim_fin is not None else 0,
            "inner_speech_sample": bytes(lng_fin["monologue_utf8"]).split(b"\x00", 1)[0].decode("utf-8", errors="ignore") if lng_fin is not None else "",
        }
        if cfg.metrics_out_path:
            os.makedirs(os.path.dirname(os.path.abspath(cfg.metrics_out_path)), exist_ok=True)
            with open(cfg.metrics_out_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, ensure_ascii=False, indent=2)
    finally:
        stop_ev.set()
        gwt_wake_ev.set()
        lang_wake_ev.set()
        for _, p, _ in procs:
            p.join(timeout=6.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        if fmap_bus is not None:
            fmap_bus.close(unlink=True)
        if ret_bus is not None:
            ret_bus.close(unlink=True)
        if vc_bus is not None:
            vc_bus.close(unlink=True)
        world_bus.close(unlink=True)
        spatial_bus.close(unlink=True)
        timing_bus.close(unlink=True)
        cog_bus.close(unlink=True)
        lang_bus.close(unlink=True)
        intent_bus.close(unlink=True)
    return summary


# ==============================================================================
# 8. 6-Stage Comprehensive Self-Verification Suite (`--mode verify_all`)
# ==============================================================================
def _gpu_isolated_stage5_and_6_worker(tmp_dir: str, out_q: mp.Queue) -> None:
    """Runs inside a dedicated spawned GPU worker so the parent test runner never imports `torch` (`Barrier 1`)."""
    cfg = Brain3DConfig(
        task_profile="turf_objective",
        enable_endogenous_broca=True,
        allow_broca_motor_bias=False,  # Plan A default!
        visual_mode=VISUAL_MODE_CALIBRATE,
        work_dir=tmp_dir,
    )
    engine = WholeBrainNeuralEngineWrapper(cfg)

    # 1. Verify Plan-A Strict Broca Motor Isolation: `max|Q_on - Q_off| == 0.000000`
    rng = np.random.default_rng(1234)
    fov = rng.uniform(0.0, 1.0, size=(FOVEA_H, FOVEA_W, FOVEA_C)).astype(np.float32)
    prop = np.zeros(PROPRIO_DIM, dtype=np.float32)
    prop[0:3] = [0.50, 0.25, 0.50]  # Normalized arena center (0.0, 1.5, 0.0)
    prop[PROPRIO_IDX_HAZARD] = 0.72
    prop[PROPRIO_IDX_AUDIO_LOUD] = 0.55
    prop[PROPRIO_IDX_SURFACE_POSTURE] = 0.35  # Exposed in open space!
    prop[PROPRIO_IDX_RESOURCE_CARRIER] = 0.75
    mc = np.zeros(MEM_COMPASS_DIM, dtype=np.float32)
    mc[MC_COV_DX : MC_COV_VALID + 1] = [0.0, -1.0, 0.25, 1.0]   # Friendly refuge South
    mc[MC_THR_DX : MC_THR_VALID + 1] = [0.0, 1.0, 0.20, 1.0]    # Hostile threat North

    c_poses = np.zeros((NUM_CANDIDATES, CONT_POSE_DIM), dtype=np.float32)
    c_poses[CAND_IDX_EVADE_REFUGE, 0:3] = [0.0, 0.2, -0.5]  # Escape South
    c_verbs = np.array([1, 4, 4, 1, VERB_EVADE_HAZARD, 6, 1, VERB_IDLE_OBSERVE], dtype=np.uint8)

    base_req = {
        "slot_id": 0,
        "episode_id": 1,
        "respawn_flag": False,
        "enable_learning": False,
        "fovea_patch": fov,
        "proprio": prop,
        "mem_compass": mc,
        "mec_grid_code": np.zeros(MEC_GRID_DIM, dtype=np.float32),
        "hd_ring_code": np.zeros(HD_RING_DIM, dtype=np.float32),
        "believed_self_pos": np.array([0.0, 1.5, 0.0], dtype=np.float32),
        "cand_poses": c_poses,
        "cand_verbs": c_verbs,
        "lang_cand_bias": np.zeros(NUM_CANDIDATES, dtype=np.float32),
    }
    res_off = engine.infer_conscious_gwt_batch([base_req])[0]

    # Reset slot state to identical initial state and inject massive synthetic Broca bias
    engine._agent_states.clear()
    req_on = dict(base_req)
    req_on["lang_cand_bias"] = np.array([-3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, +5.0], dtype=np.float32)
    res_on = engine.infer_conscious_gwt_batch([req_on])[0]
    max_q_diff = float(np.max(np.abs(res_on["q_values"] - res_off["q_values"])))
    broca_live = engine.infer_broca_utterance({
        "gwt_workspace": res_off["gwt_workspace"],
        "proto_embed": res_off["proto_embed"],
        "slot_ctx64": res_off["slot_ctx64"],
        "proto_sym_id": int(res_off["proto_sym_id"]),
        "in_refuge": False,
        "carrying_obj": True,
        "hazard_level": 0.72,
        "audio_loud": 0.55,
    })
    broca_align_cos = float(broca_live.get("concept_align_cos", -2.0))
    broca_bias_abs_max = float(np.max(np.abs(broca_live["cand_bias"])))

    # 2. Verify Anti-Freeze Veto & Active Escape Veto Exemption under exposed high threat
    low_surv = np.full(NUM_CANDIDATES, 0.18, dtype=np.float32)
    low_surv[7] = 0.92  # Even if world model falsely thinks freezing is "safe", Anti-Freeze Veto must reject M7!
    q_star, _, _, _, _, veto_b = compute_gene_modulated_mip_and_fr(
        res_on["q_values"], low_surv, res_on["pred_adv_probs"], res_on["gwt_workspace"],
        c_poses, c_verbs, prop, mc, None, cfg,
    )
    chosen_under_ambush = int(np.argmax(q_star))

    # 3. Stage 6: Stereo Retinotopic Depth Calibration & Inference Audit
    arena = StandaloneTactical3DArena(cfg)
    st0 = arena.step(np.zeros(6, dtype=np.float32), VERB_APPROACH_HOVER, False, np.array([0.0, -0.15, 6.0], dtype=np.float32), 1.0 / 60.0)
    d_out = {}
    for _ in range(6):
        d_out = engine.calibrate_and_infer_depth({
            "stereo_rgb": st0["stereo_rgb"],
            "teacher_fovea": st0["teacher_fovea"],
            "train": True,
        })

    ckpt_p = os.path.join(tmp_dir, "stage5_roundtrip.pt")
    engine.save_checkpoint(ckpt_p)
    meta_loaded = load_checkpoint_contract_meta(ckpt_p)

    # 4. Whole-Brain Gradient Coverage (all 12 core models incl. v2.3.1 protolang) & Safe S-4 Sleep Consolidation Audit
    engine._agent_states.clear()
    engine.replay.clear()
    engine.replay_priorities.clear()
    engine.cfg.online_update_interval = 9999
    for step_i in range(16):
        req_step = dict(base_req)
        req_step["slot_id"] = 7
        req_step["episode_id"] = 99
        req_step["enable_learning"] = True
        req_step["physics_tick"] = step_i * 6
        req_step["caregiver_text"] = pack_protolang_wire_tag(step_i % 8, (step_i * 3) % 16, step_i % 8)
        req_step["fovea_patch"] = rng.uniform(0.0, 1.0, size=(FOVEA_H, FOVEA_W, FOVEA_C)).astype(np.float32)
        prop_step = prop.copy()
        prop_step[PROPRIO_IDX_HAZARD] = 0.72 if (step_i % 2 == 0) else 0.10
        prop_step[PROPRIO_IDX_SURFACE_POSTURE] = 0.35 if (step_i % 2 == 0) else 0.92
        req_step["proprio"] = prop_step
        res_step = engine.infer_conscious_gwt_batch([req_step])[0]
        c_idx = step_i % NUM_CANDIDATES
        engine.record_transition_and_maybe_train({
            "slot_id": 7,
            "episode_id": 99,
            "reward": 1.2 if (step_i % 3 == 0) else -0.4,
            "hazard": float(prop_step[PROPRIO_IDX_HAZARD]),
            "next_hazard": 0.65 if (step_i % 2 == 0) else 0.15,
            "obj_adv_delta": 0.02 if (step_i % 3 == 0) else 0.0,
            "done": bool(step_i == 15),
            "respawn": bool(step_i == 7),
            "episode_score": float(step_i),
            "enable_learning": True,
            "fovea_patch": req_step["fovea_patch"],
            "ventral_patch": derive_ventral_fallback_from_dorsal_16(req_step["fovea_patch"]),
            "proprio": prop_step,
            "mem_compass": mc,
            "mec_grid_code": req_step["mec_grid_code"],
            "hd_ring_code": req_step["hd_ring_code"],
            "gwt_workspace": res_step["gwt_workspace"],
            "rssm_h": res_step["rssm_h"],
            "cand_feats32": res_step["cand_feats32"],
            "chosen_cand_feat32": res_step["cand_feats32"][c_idx],
            "chosen_idx": c_idx,
            "chosen_verb": int(c_verbs[c_idx]),
            "proto_sym_id": int(res_step["proto_sym_id"]),
            "proto_embed": res_step["proto_embed"],
            "world_surprise": float(res_step["world_surprise"]),
            "self_surprise": float(res_step["self_surprise"]),
            "friendly_turf_ratio": float(0.10 + 0.03 * step_i),
            "ally_ref_targets": (step_i % 4, (step_i + 1) % 4, step_i % 5),
            "next_state": {
                "fovea_patch": req_step["fovea_patch"],
                "ventral_patch": derive_ventral_fallback_from_dorsal_16(req_step["fovea_patch"]),
                "proprio": prop_step,
                "mem_compass": mc,
                "mec_grid_code": req_step["mec_grid_code"],
                "hd_ring_code": req_step["hd_ring_code"],
                "cand_feats32": res_step["cand_feats32"],
                "friendly_turf_ratio": float(0.13 + 0.03 * step_i),
            },
        })

    replay_count_after_16 = len(engine.replay)
    chunk4_count_after_16 = len(engine.chunk4_ring)
    train_loss = engine._train_minibatch(batch_size=16)
    core_keys = (
        "foveal_enc", "hazard_net", "d3qn", "rssm", "slot_cortex",
        "topo_adapter", "concept_grounder", "gwt", "self_model", "strat_tf", "broca", "protolang",
    )
    missing_grad_params = []
    nonfinite_grad_params = []
    for mk in core_keys:
        for pn, p in engine.models[mk].named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                missing_grad_params.append(f"{mk}.{pn}")
            elif not bool(engine.torch.isfinite(p.grad).all().item()):
                nonfinite_grad_params.append(f"{mk}.{pn}")

    # Verify sign-aligned Shadow-Tangent Zero-Gate has NO negative-side gradient cancellation deadzone!
    from brain3d_torch_models import apply_zero_gate
    g_neg = engine.torch.nn.Parameter(engine.torch.tensor([-0.18], dtype=engine.torch.float32))
    b_neg = engine.torch.tensor([1.0], dtype=engine.torch.float32, requires_grad=True)
    y_neg = apply_zero_gate(g_neg, b_neg, training=True, warm_gain=0.22)
    y_neg.sum().backward()
    assert b_neg.grad is not None and float(b_neg.grad.item()) < -0.30, (
        f"apply_zero_gate negative-side gradient deadzone detected: grad={b_neg.grad}"
    )
    # Verify core models return to eval() mode after training step
    assert all(not engine.models[mk].training for mk in core_keys), "Core models should be in eval() outside training!"

    sleep_res = engine.run_sleep_consolidation(epochs=4)
    gwt_norm_mean = float(engine.models["gwt"].broadcast_norm.weight.mean().item())

    # 4.5 Verify Stage-2 Fixes: Multi-Slot N-Step Isolation, 1-Step vs N-Step Next-State Separation,
    #     Efference-Copy `notify_chosen_action` Non-Overwrite, PER IS Weights & StrategicTransformer PosEmb!
    engine.replay.clear()
    engine.cfg.online_update_interval = 9999
    n_h = int(getattr(engine, "nstep_horizon", 6))
    for k_step in range(n_h):
        # Interleave Slot 10 (reward=+10.0) and Slot 11 (reward=-5.0) simultaneously!
        for sid, rew_s, fv_base in ((10, 10.0, 0.10 * (k_step + 1)), (11, -5.0, 0.50 + 0.05 * k_step)):
            ns_fov = np.full((FOVEA_H, FOVEA_W, FOVEA_C), fv_base, dtype=np.float32)
            engine.record_transition_and_maybe_train({
                "slot_id": sid,
                "episode_id": 500,
                "reward": rew_s,
                "hazard": 0.1,
                "next_hazard": 0.1,
                "obj_adv_delta": 0.01,
                "done": False,
                "respawn": False,
                "enable_learning": False,
                "fovea_patch": np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32),
                "ventral_patch": np.zeros((FOVEA_H, FOVEA_W, VENTRAL_C), dtype=np.float32),
                "proprio": prop.copy(),
                "mem_compass": mc.copy(),
                "mec_grid_code": np.zeros(MEC_GRID_DIM, dtype=np.float32),
                "hd_ring_code": np.zeros(HD_RING_DIM, dtype=np.float32),
                "gwt_workspace": res_off["gwt_workspace"],
                "rssm_h": res_off["rssm_h"],
                "cand_feats32": res_off["cand_feats32"],
                "chosen_cand_feat32": res_off["cand_feats32"][0],
                "chosen_idx": 0,
                "chosen_verb": 1,
                "proto_sym_id": 0,
                "proto_embed": res_off["proto_embed"],
                "world_surprise": 0.2,
                "self_surprise": 0.1,
                "next_state": {
                    "fovea_patch": ns_fov,
                    "ventral_patch": np.zeros((FOVEA_H, FOVEA_W, VENTRAL_C), dtype=np.float32),
                    "proprio": prop.copy(),
                    "mem_compass": mc.copy(),
                    "mec_grid_code": np.zeros(MEC_GRID_DIM, dtype=np.float32),
                    "hd_ring_code": np.zeros(HD_RING_DIM, dtype=np.float32),
                    "cand_feats32": res_off["cand_feats32"],
                },
            })
    assert len(engine.replay) == 2, f"Expected exactly 2 committed {n_h}-step transitions (1 per slot), got {len(engine.replay)}"
    tr_s10 = engine.replay[0]
    tr_s11 = engine.replay[1]
    geom_sum = sum(0.96 ** k for k in range(n_h))
    exp_ret10 = 10.0 * geom_sum
    exp_ret11 = -5.0 * geom_sum
    assert abs(float(tr_s10["nstep_return"]) - exp_ret10) < 1e-4 and abs(float(tr_s11["nstep_return"]) - exp_ret11) < 1e-4
    assert abs(float(tr_s10["rssm_rew_target"]) - 10.0) < 1e-4, f"RSSM reward target scale mismatch: {tr_s10['rssm_rew_target']}"
    assert abs(float(tr_s10["next_state_1step"]["fovea_patch"][0, 0, 0]) - 0.10) < 1e-5
    assert abs(float(tr_s10["next_state_nstep"]["fovea_patch"][0, 0, 0]) - (0.10 * n_h)) < 1e-5

    # Verify delayed `record_transition` NEVER overwrites live step-t `prev_cand_feat32`!
    req_s20 = dict(base_req)
    req_s20["slot_id"] = 20
    req_s20["episode_id"] = 600
    out_s20 = engine.infer_conscious_gwt_batch([req_s20])[0]
    cf_live = np.full(CFEAT_DIM, 0.77, dtype=np.float32)
    cf_stale = np.full(CFEAT_DIM, -0.99, dtype=np.float32)
    engine.notify_chosen_action(20, cf_live)
    engine.record_transition_and_maybe_train({
        **tr_s10, "slot_id": 20, "episode_id": 600, "chosen_cand_feat32": cf_stale, "done": True
    })
    efference_preserved = bool(np.allclose(engine._agent_states[20]["prev_cand_feat32"], cf_live))
    assert efference_preserved, "Delayed record_transition overwrote live step-t efference copy!"

    # Restore 16-item replay for downstream NaN/Q-spike rollback tests & verify StrategicTransformer temporal sensitivity
    engine.replay.clear()
    for step_i in range(16):
        engine.replay.push(dict(tr_s10, reward_1step=1.0, rssm_rew_target=1.0, nstep_return=2.5, nstep_gamma=0.88, nstep_done=False), 0.5 + 0.1 * step_i)
    _, _, is_w_sample = engine.replay.sample_prioritized(8, alpha=0.60, beta=0.60)
    assert float(np.max(is_w_sample)) == 1.0 and float(np.min(is_w_sample)) > 0.0

    with engine.torch.no_grad():
        seq_test = engine.torch.linspace(-1.0, 1.0, 8 * 160, device=engine.device).reshape(1, 8, 160)
        # Reverse ONLY historical prefix frames [0..6] while keeping current frame [7] identical (true non-Bag-of-States test!)
        seq_rev = engine.torch.cat([engine.torch.flip(seq_test[:, :7, :], dims=[1]), seq_test[:, 7:, :]], dim=1)
        stf_out1, _, _ = engine.models["strat_tf"](seq_test)
        stf_out2, _, _ = engine.models["strat_tf"](seq_rev)
        strat_tf_order_diff = float((stf_out1 - stf_out2).abs().max().item())
    strat_tf_is_toplevel = "<locals>" not in type(engine.models["strat_tf"]).__qualname__

    # 4.6 v2.4.0 Multi-Horizon Hindsight Future Backfill & Zero-Gate Legacy Checkpoint Compatibility Audit
    engine.replay.clear()
    engine._clear_temporal_queues()
    for step_h in range(16):
        p_h = prop.copy()
        p_h[PROPRIO_IDX_POS_X] = float(np.clip(0.30 + 0.02 * step_h, 0.05, 0.95))
        p_h[PROPRIO_IDX_POS_Z] = float(np.clip(0.20 + 0.03 * step_h, 0.05, 0.95))
        p_h[PROPRIO_IDX_OBJ_PROGRESS] = float(np.clip(0.40 + 0.02 * step_h, 0.0, 1.0))
        mc_h = mc.copy()
        mc_h[MC_SURF_N : MC_SURF_W + 1] = float(np.clip(0.20 + 0.03 * step_h, 0.0, 1.0))
        if step_h >= 5:
            mc_h[MC_THR_DX] = 0.0
            mc_h[MC_THR_DZ] = 1.0
            mc_h[MC_THR_DIST] = 0.15
            mc_h[MC_THR_VALID] = 1.0
        else:
            mc_h[MC_THR_VALID] = 0.0
        engine.record_transition_and_maybe_train({
            "slot_id": 31,
            "episode_id": 777,
            "reward": 0.4,
            "hazard": 0.1,
            "next_hazard": 0.1,
            "obj_adv_delta": 0.02,
            "done": bool(step_h == 15),
            "respawn": False,
            "enable_learning": False,
            "fovea_patch": np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32),
            "ventral_patch": np.zeros((FOVEA_H, FOVEA_W, VENTRAL_C), dtype=np.float32),
            "proprio": p_h,
            "mem_compass": mc_h,
            "mec_grid_code": np.zeros(MEC_GRID_DIM, dtype=np.float32),
            "hd_ring_code": np.zeros(HD_RING_DIM, dtype=np.float32),
            "gwt_workspace": res_off["gwt_workspace"],
            "rssm_h": res_off["rssm_h"],
            "cand_feats32": res_off["cand_feats32"],
            "chosen_cand_feat32": res_off["cand_feats32"][0],
            "chosen_idx": 0,
            "chosen_verb": 1,
            "proto_sym_id": 0,
            "proto_embed": res_off["proto_embed"],
            "world_surprise": 0.1,
            "self_surprise": 0.05,
            "friendly_turf_ratio": float(0.10 + 0.025 * step_h),
            "next_state": {
                "fovea_patch": np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32),
                "ventral_patch": np.zeros((FOVEA_H, FOVEA_W, VENTRAL_C), dtype=np.float32),
                "proprio": p_h,
                "mem_compass": mc_h,
                "mec_grid_code": np.zeros(MEC_GRID_DIM, dtype=np.float32),
                "hd_ring_code": np.zeros(HD_RING_DIM, dtype=np.float32),
                "cand_feats32": res_off["cand_feats32"],
                "friendly_turf_ratio": float(0.125 + 0.025 * step_h),
            },
        })
    tr_h0 = engine.replay[0]
    assert float(tr_h0["wm_mid_weight"]) >= 0.99 and float(tr_h0["wm_long_weight"]) >= 0.99, (
        f"Expected full mid/long hindsight backfill weights (1.0), got mid={tr_h0['wm_mid_weight']}, long={tr_h0['wm_long_weight']}"
    )
    assert float(tr_h0["wm_sp16_tgt"][1]) > 0.45 and float(tr_h0["wm_sp16_tgt"][14]) > 0.50, (
        f"Expected positive hindsight displacement & turf spread targets, got sp16={tr_h0['wm_sp16_tgt']}"
    )
    assert float(tr_h0["wm_opp_mid_pres"]) > 0.5 and float(tr_h0["wm_opp_long_xy"][1]) > 0.45, (
        f"Expected hindsight future opponent presence & forward Z relative target, got mid_p={tr_h0['wm_opp_mid_pres']}, long_xy={tr_h0['wm_opp_long_xy']}"
    )
    # Restore 16-item replay after backfill check so downstream rollback tests keep identical batch size
    engine.replay.clear()
    for step_i in range(16):
        engine.replay.push(dict(tr_s10, reward_1step=1.0, rssm_rew_target=1.0, nstep_return=2.5, nstep_gamma=0.88, nstep_done=False), 0.5 + 0.1 * step_i)

    # Verify v2.3.x legacy checkpoint compatibility: zeroed gates must yield EXACT 0.000000 perturbation on `strat_tf`
    with engine.torch.no_grad():
        stf_m = engine.models["strat_tf"]
        g_ps_bak = stf_m.pred_strat_gate.data.clone()
        g_pf_bak = stf_m.pred_focus_gate.data.clone()
        stf_m.pred_strat_gate.data.zero_()
        stf_m.pred_focus_gate.data.zero_()
        h_dummy = engine.torch.randn((1, RSSM_DETER_DIM), device=engine.device)
        e_no_h, ml_no_h, fo_no_h = stf_m(seq_test)
        e_with_h, ml_with_h, fo_with_h, wp8_chk = stf_m(seq_test, rssm_h=h_dummy, return_world_pred=True)
        v24_zero_gate_diff = float(
            max(
                (e_with_h - e_no_h).abs().max().item(),
                (ml_with_h - ml_no_h).abs().max().item(),
                (fo_with_h - fo_no_h).abs().max().item(),
            )
        )
        assert v24_zero_gate_diff < 1e-6 and tuple(wp8_chk.shape) == (1, 8), (
            f"v2.4.0 zero-gate compatibility broken: max_diff={v24_zero_gate_diff}"
        )
        stf_m.pred_strat_gate.data.copy_(g_ps_bak)
        stf_m.pred_focus_gate.data.copy_(g_pf_bak)

    # 5. Contrastive InfoNCE + Foreground-Slot MIL-InfoNCE Non-Collapse Audit (`concept_grounder` + `broca.encode_tokens`)
    torch_m = engine.torch
    F_m = engine.F
    cg_test = type(engine.models["concept_grounder"])().to(engine.device)
    br_test = type(engine.models["broca"])().to(engine.device)
    opt_cg = torch_m.optim.AdamW(list(cg_test.parameters()) + list(br_test.parameters()), lr=6e-3)
    vis_concepts = torch_m.randn((8, MULTIMODAL_EMBED_DIM), device=engine.device)
    slot_ps_test = torch_m.zeros((8, NUM_OBJECT_SLOTS, VIS8_C), device=engine.device)
    slot_cd_test = torch_m.zeros((8, NUM_OBJECT_SLOTS, 3), device=engine.device)
    slot_cd_test[:, 0, 2] = -0.75   # Slot 0 far background
    slot_cd_test[:, 1:, 2] = 0.45   # Slots 1..3 foreground objects
    proto_ids_test = torch_m.arange(8, dtype=torch_m.long, device=engine.device) * 3
    tok_concepts = torch_m.zeros((8, INNER_SPEECH_MAX_LEN), dtype=torch_m.long, device=engine.device)
    for ci in range(8):
        slot_ps_test[ci, 0] = 0.05  # Common floor background in Slot 0
        slot_ps_test[ci, 1 + (ci % 3), ci % VIS8_C] = 0.90  # Distinct foreground object in Slots 1..3
        tok_concepts[ci, 0] = GroundedVocabulary512.BOS_ID
        tok_concepts[ci, 1] = GroundedVocabulary512.PROTO_OFFSET + ci * 3
        tok_concepts[ci, 2] = 36 + ci * 4
        tok_concepts[ci, 3] = 37 + ci * 4
        tok_concepts[ci, 4] = GroundedVocabulary512.EOS_ID
    for _ in range(35):
        opt_cg.zero_grad()
        w_emb = br_test.encode_tokens(tok_concepts)
        l_nce = cg_test.alignment_loss(
            vis_concepts, w_emb, token_ids=tok_concepts,
            slot_pstats=slot_ps_test, slot_coords=slot_cd_test, proto_ids=proto_ids_test,
        )
        l_nce.backward()
        opt_cg.step()
    with torch_m.no_grad():
        v_n = F_m.normalize(cg_test.vis_proj(vis_concepts), dim=-1)
        l_n = F_m.normalize(cg_test.lang_proj(br_test.encode_tokens(tok_concepts)), dim=-1)
        sim_m = v_n @ l_n.transpose(0, 1)
        eye8 = torch_m.eye(8, dtype=torch_m.bool, device=engine.device)
        infonce_pos_cos = float(sim_m[eye8].mean().item())
        infonce_neg_cos = float(sim_m[~eye8].mean().item())
        v_sl = cg_test.encode_visual_slots(slot_ps_test, slot_cd_test)
        fg_best_cos = float((v_sl[:, 1:] * l_n.unsqueeze(1)).sum(dim=-1).max(dim=-1).values.mean().item())
        bg_slot0_cos = float((v_sl[:, 0] * l_n).sum(dim=-1).mean().item())
        slot_mil_fg_minus_bg = fg_best_cos - bg_slot0_cos

    # 6. Immediate NaN & Q-Explosion 100% Anchor Rollback + `optimizer.state.clear()` Audit
    assert engine._snapshot_anchor_weights() is True
    assert len(engine.optimizer.state) > 0, "Expected populated AdamW state prior to NaN injection!"
    anchor_b0 = float(engine._anchor_weights["d3qn"]["val_head.2.bias"][0].item())
    with torch_m.no_grad():
        engine.models["d3qn"].val_head[-1].weight.data[0, 0] = float("nan")
    rb_loss_nan = engine._train_minibatch(batch_size=16)
    opt_state_after_nan = len(engine.optimizer.state)
    nan_restored_ok = bool(torch_m.isfinite(engine.models["d3qn"].val_head[-1].weight).all().item())

    # Re-populate AdamW state with 1 clean step, then trigger Q-explosion (`|Q| > 50`)
    clean_loss_after_rb = engine._train_minibatch(batch_size=16)
    assert len(engine.optimizer.state) > 0
    with torch_m.no_grad():
        engine.models["d3qn"].val_head[-1].bias.data[0] = 120.0
    rb_loss_qspike = engine._train_minibatch(batch_size=16)
    opt_state_after_qspike = len(engine.optimizer.state)
    restored_b0 = float(engine.models["d3qn"].val_head[-1].bias.data[0].item())

    out_q.put({
        "plan_a_max_q_diff": max_q_diff,
        "broca_align_cos": broca_align_cos,
        "broca_bias_abs_max": broca_bias_abs_max,
        "chosen_under_ambush": chosen_under_ambush,
        "chosen_verb_under_ambush": int(c_verbs[chosen_under_ambush]),
        "veto_triggered": bool(veto_b),
        "depth_shape": list(d_out["pred_fovea_patch"].shape),
        "depth_calib_steps": int(d_out["calib_steps_done"]),
        "ckpt_meta_schema": str(meta_loaded.get("schema", "")),
        "train_loss": float(train_loss),
        "missing_grad_params": missing_grad_params,
        "nonfinite_grad_params": nonfinite_grad_params,
        "sleep_mean_loss": float(sleep_res["mean_loss"]),
        "gwt_norm_mean": gwt_norm_mean,
        "infonce_pos_cos": infonce_pos_cos,
        "infonce_neg_cos": infonce_neg_cos,
        "slot_mil_fg_minus_bg": float(slot_mil_fg_minus_bg),
        "vis_pred_surp_active": float(res_step["vis_pred_surprise"]),
        "self_surp_active": float(res_step["self_surprise"]),
        "ign_active": float(res_step["ignition"]),
        "nan_rollback_count": int(engine.nan_rollback_count),
        "opt_state_after_nan": opt_state_after_nan,
        "opt_state_after_qspike": opt_state_after_qspike,
        "nan_restored_ok": nan_restored_ok,
        "rb_loss_nan": float(rb_loss_nan),
        "rb_loss_qspike": float(rb_loss_qspike),
        "clean_loss_after_rb": float(clean_loss_after_rb),
        "qspike_bias_restore_err": abs(restored_b0 - anchor_b0),
        "replay_count_after_16": int(replay_count_after_16),
        "chunk4_count_after_16": int(chunk4_count_after_16),
        "strat_tf_order_diff": float(strat_tf_order_diff),
        "strat_tf_is_toplevel": bool(strat_tf_is_toplevel),
    })


def run_full_self_verification() -> bool:
    """
    Execute all 7 automated verification stages with zero residual test files (`TemporaryDirectory`).
    """
    print("=" * 78)
    print("  Universal Brain 3D v2.4.0 — 7-Stage End-to-End Verification Suite")
    print("=" * 78)

    # --- STAGE 1: Wire Framing (`UB3D` v1/v2, `UBMC`, `UBNT`, `UBNC`, `UBND`) & SeqLock CRC32 ---
    p_v1 = pack_ub3d_sensory_frame(
        frame_seq=7, timestamp_ns=123456, episode_id=2, action_epoch=3, flags=1 | 16,
        self_pos=np.array([1.0, 1.5, -2.0], dtype=np.float32),
        self_vel=np.array([0.2, 0.0, 1.1], dtype=np.float32),
        self_yaw_pitch=np.array([0.1, -0.1], dtype=np.float32),
        step_reward=1.25, hazard_level=0.3,
        proprio=np.zeros(PROPRIO_DIM, dtype=np.float32),
        visible_entities=np.zeros((MAX_ENTITIES, ENTITY_DIM), dtype=np.float32),
        visible_count=2,
        fovea_patch=np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32),
        caregiver_text="目標確保 前進護衛",
    )
    assert len(p_v1) == UB3D_TOTAL_BYTES == 6296
    u_v1 = unpack_ub3d_sensory_frame(p_v1)
    assert u_v1 is not None and u_v1["respawn_flag"] is True and abs(u_v1["step_reward"] - 1.25) < 1e-6

    p_v2 = pack_ub3d_sensory_frame(
        frame_seq=8, timestamp_ns=223456, episode_id=2, action_epoch=4, flags=1,
        self_pos=np.zeros(3, dtype=np.float32), self_vel=np.zeros(3, dtype=np.float32),
        self_yaw_pitch=np.zeros(2, dtype=np.float32), step_reward=0.5, hazard_level=0.1,
        proprio=np.zeros(PROPRIO_DIM, dtype=np.float32),
        visible_entities=np.zeros((MAX_ENTITIES, ENTITY_DIM), dtype=np.float32),
        visible_count=0,
        fovea_patch=np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32),
        proto_version=UNITY_PROTO_VERSION_V2,
        stereo_rgb=np.full((2, RETINA_H, RETINA_W, RETINA_C), 120, dtype=np.uint8),
        teacher_fovea=np.ones((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32) * 0.5,
        visual_mode_id=2, teacher_valid=True, retina_valid=True,
    )
    assert len(p_v2) == UB3D_V2_TOTAL_BYTES == 34968
    u_v2 = unpack_ub3d_sensory_frame(p_v2)
    assert u_v2 is not None and u_v2["retina_valid"] is True and int(u_v2["stereo_rgb"][0, 0, 0, 0]) == 120

    mc_pkt = pack_ubmc_motor_command(
        cmd_seq=9, episode_id=2, action_epoch=4, motor_verb=VERB_RELEASE_PLACE,
        commit_gate_open=True, veto_active=False, hold_reason_id=0,
        target_pose=np.array([0.2, 0.0, 0.5, 0.35, -0.12, 0.9], dtype=np.float32),
        gaze_ypd=np.array([0.35, -0.12, 6.0], dtype=np.float32),
        telemetry6=np.zeros(6, dtype=np.float32),
        inner_speech_tag="偏差射撃·塗拡",
        time_scale=2.0,
    )
    assert len(mc_pkt) == UBMC_TOTAL_BYTES == 128
    u_mc = unpack_ubmc_motor_command(mc_pkt)
    assert u_mc is not None and abs(u_mc["time_scale"] - 2.0) < 1e-3 and abs(float(u_mc["target_pose"][3]) - 0.35) < 1e-5

    ubnt_pkt = pack_ubnt_neural_telemetry(
        seq=1, timestamp_ns=999, episode_id=1, action_epoch=1, physics_tick=10,
        chosen_cand_idx=2, s1_fast_cand_idx=2, commit_gate_open=True, veto_active=False,
        timing_mode=0, hold_reason_id=0, coach_brake_active=False, sleep_active=False, sleep_stage=0,
        virtual_alert_active=False, endogenous_active=True, proto_sym_id=3, proto_mod_id=1, believed_count=4,
        cand_verbs=np.zeros(8, dtype=np.uint8), holds_triggered=1, opportunities_caught=1,
        loop_closures_total=2, virtual_alert_count=0, scalars24=np.zeros(24, dtype=np.float32),
        gwt_alpha=np.full(5, 0.2, dtype=np.float32), gwt_workspace=np.zeros(GWT_DIM, dtype=np.float32),
        rssm_h=np.zeros(RSSM_DETER_DIM, dtype=np.float32), latent_z=np.zeros(LATENT_Z_DIM, dtype=np.float32),
        z_topdown_delta=np.zeros(LATENT_Z_DIM, dtype=np.float32), mec_grid_code=np.zeros(MEC_GRID_DIM, dtype=np.float32),
        hd_ring_code=np.zeros(HD_RING_DIM, dtype=np.float32), self_state=np.zeros(SELF_MODEL_DIM, dtype=np.float32),
        q_values=np.zeros(8, dtype=np.float32), q_raw_values=np.zeros(8, dtype=np.float32),
        survival_probs=np.ones(8, dtype=np.float32), policy_probs=np.full(8, 0.125, dtype=np.float32),
        mip_q_star=np.zeros(8, dtype=np.float32), cand_poses=np.zeros((8, 6), dtype=np.float32),
        stn_gains=np.ones(4, dtype=np.float32), believed_self_pos=np.zeros(3, dtype=np.float32),
        pose_drift_vec=np.zeros(3, dtype=np.float32), inner_speech_text="◆03·前進",
    )
    assert len(ubnt_pkt) == UBNT_TOTAL_BYTES == 3636 and unpack_ubnt_neural_telemetry(ubnt_pkt) is not None
    ubnd_pkt = pack_ubnd_neural_depth(
        episode_id=1, physics_tick=10, visual_mode_id=1, depth_source_id=1, depth_infer_ms=1.5,
        depth_norm_16x16=np.full((16, 16), 0.5, dtype=np.float32), uncert_16x16=np.full((16, 16), 0.1, dtype=np.float32),
    )
    assert len(ubnd_pkt) == UBND_TOTAL_BYTES == 536 and unpack_ubnd_neural_depth(ubnd_pkt) is not None

    atom_bus = SharedSingleRegionBus(f"b3d_atom_race_{os.getpid()}", np.dtype([("x", "<f4")]), create=True)
    try:
        def _populate_with_concurrent_atoms(arr: np.ndarray) -> None:
            arr[0]["x"] = 3.25
            atom_bus.slot.set_header_atom(0, 0x11)
            atom_bus.slot.set_header_atom(1, 0x22)
            atom_bus.slot.set_header_atom(2, 0x83)
            atom_bus.slot.set_header_atom(3, 0x44)
        atom_bus.slot.publish(_populate_with_concurrent_atoms)
        rec_atom, _ = atom_bus.read_latest()
        assert rec_atom is not None and abs(float(rec_atom["x"]) - 3.25) < 1e-5
        got_atoms = tuple(atom_bus.slot.get_header_atom(i) for i in range(4))
        assert got_atoms == (0x11, 0x22, 0x83, 0x44), f"SeqLock header atom race corruption: {got_atoms}"
    finally:
        atom_bus.close(unlink=True)
    print("[PASS] Stage 1: UB3D(v1/v2)/UBMC/UBNT/UBNC/UBND Binary Wire, CRC32 & Lockless Header Atom Isolation Verified.")

    # --- STAGE 2: Strict Barrier 1 Audit ---
    assert "torch" not in sys.modules, "Barrier 1 violated in parent verification process!"
    print("[PASS] Stage 2: Strict Barrier 1 Verified (Zero `torch` in parent/CPU modules).")

    # --- STAGE 3: 4-Layer Spatial Field Map, Respawn Continuity, Landmark SLAM & Ballistic Lead-Aim ---
    cfg_sp = Brain3DConfig(task_profile="turf_objective")
    hippo = EntorhinalHippocampal3DEngineV2(cfg_sp)
    cereb = Cerebellar3DKinematicPredictorV2(cfg_sp)

    # Synthetic floor patch with Friendly Turf (`0.78`)
    fov_friendly = np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32)
    fov_friendly[9:, :, 0] = 0.65
    fov_friendly[9:, :, 2] = 0.95
    fov_friendly[9:, :, 3] = 0.78
    prop_sp = np.zeros(PROPRIO_DIM, dtype=np.float32)
    prop_sp[PROPRIO_IDX_SURFACE_POSTURE] = 0.80

    vis_ents = np.zeros((MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
    # Moving hostile target at (2.0, 1.5, 6.0) moving +X at 4.0 m/s (must NOT anchor SLAM, MUST produce +X lead!)
    vis_ents[0] = [201.0, 2.0, 1.5, 6.0, 4.0, 0.0, 0.0, 0.75, SemanticTag.OPPONENT_AGENT, 0.95]
    # Stationary pedestal landmark at (0.0, 1.2, 12.0) (MUST anchor SLAM!)
    vis_ents[1] = [11.0, 0.0, 1.2, 12.0, 0.0, 0.0, 0.0, 1.30, SemanticTag.ATTACK_GOAL_PEDESTAL, 0.98]

    fake_w = {
        "episode_id": 1, "self_pos": np.array([0.0, 1.5, -2.0], dtype=np.float32),
        "self_vel": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "self_yaw_pitch": np.array([0.0, -0.25], dtype=np.float32),
        "proprio": prop_sp, "visible_count": 2, "visible_entities": vis_ents,
        "fovea_patch": fov_friendly, "hazard_level": 0.2,
    }
    sp1 = hippo.step(fake_w, 1.0 / 60.0)
    assert 11 in hippo.landmark_anchors and 201 not in hippo.landmark_anchors, "Moving opponent leaked into SLAM anchors!"
    assert sp1["friendly_turf_ratio"] > 0.05, "4-layer field map failed to integrate friendly floor rays!"

    lead_pt, _, _, _ = cereb.predict_lead_and_crossfire(sp1["believed_self_pos"], sp1["believed_entities"], sp1["believed_count"])
    assert float(lead_pt[0]) > 2.8, f"Ballistic lead-aim failed to lead moving +X target (got x={lead_pt[0]:.2f})"

    # Trigger mid-episode respawn jump back to South spawn (0, 1.5, -12.5) within SAME episode_id=1
    fake_w_respawn = dict(fake_w)
    fake_w_respawn["self_pos"] = np.array([0.0, 1.5, -12.5], dtype=np.float32)
    prop_rs = prop_sp.copy()
    prop_rs[PROPRIO_IDX_TRANSIT_RESPAWN] = 1.0
    fake_w_respawn["proprio"] = prop_rs
    fake_w_respawn["visible_count"] = 0
    sp2 = hippo.step(fake_w_respawn, 1.0 / 60.0, respawn_atom=1)
    assert sp2["respawn_event_flag"] == 1
    assert np.sum(hippo.field_map.occ_state == MultiLayerCognitiveFieldMap3D.FREE) >= 5, "Field map lost stage memory on respawn!"
    assert float(np.linalg.norm(sp2["pose_drift_vec"])) < 1e-4, "EKF pose drift was not re-anchored on respawn!"

    # Verify Audit ④: Retinotopic `vis_slot_coords` + `vis_slot_valence` unprojection into 3D active gaze (and untrained-uniform safety!)
    hippo.volumetric_fog.fill(0.45)  # Moderate fog so foveation saccade can engage
    unif_coords = np.zeros((NUM_OBJECT_SLOTS, 3), dtype=np.float32)
    unif_coords[:, 0] = 0.70
    unif_val = np.full((NUM_OBJECT_SLOTS, 3), 0.50, dtype=np.float32)  # Uniform untrained sigmoid(0)=0.50 must NOT hijack gaze!
    fake_w_slot = dict(fake_w_respawn)
    fake_w_slot["proprio"] = prop_sp.copy()
    fake_w_slot["self_yaw_pitch"] = np.array([0.0, 0.0], dtype=np.float32)
    sp_unif = hippo.step(fake_w_slot, 1.0 / 60.0, respawn_atom=1, vis_slot_coords=unif_coords, vis_slot_valence=unif_val)
    assert hippo.slot_foveate_ticks == 0, "Uniform untrained slot valences falsely hijacked foveation!"

    sal_coords = np.zeros((NUM_OBJECT_SLOTS, 3), dtype=np.float32)
    sal_coords[0] = [0.65, 0.0, 0.35]  # Right-hemifield (+u -> +X/+yaw) foreground object
    sal_val = np.full((NUM_OBJECT_SLOTS, 3), 0.12, dtype=np.float32)
    sal_val[0] = [0.92, 0.25, 0.10]    # High-contrast hostile slot!
    sp_sal = hippo.step(fake_w_slot, 1.0 / 60.0, respawn_atom=1, vis_slot_coords=sal_coords, vis_slot_valence=sal_val)
    assert float(sp_sal["active_gaze_ypd"][0]) > 0.20, f"Slot unprojection failed to orient +yaw toward +u slot (got {sp_sal['active_gaze_ypd'][0]:.3f})"

    # Verify Stage-Keyed Hippocampal Structural Schema Carryover vs. Multi-Stage Clean Reset!
    hippo.set_learning_context(False)  # Inference mode in 'adaptive' => 100% same-stage structural carryover!
    fake_ep2_same_stage = dict(fake_w_slot)
    fake_ep2_same_stage["episode_id"] = 2
    fake_ep2_same_stage["stage_id"] = 1
    fake_ep2_same_stage["visible_count"] = 0
    fake_ep2_same_stage["fovea_patch"] = np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32)
    fake_ep2_same_stage["proprio"] = np.zeros(PROPRIO_DIM, dtype=np.float32)
    hippo.step(fake_ep2_same_stage, 1.0 / 60.0, respawn_atom=1)
    assert hippo.carried_over_this_episode is True, "Expected structural schema carryover on Episode 2 with SAME stage_id=1!"
    assert 11 in hippo.landmark_anchors and 201 not in hippo.memory_slots, "Expected static SLAM landmark preserved & dynamic opponent cleared!"
    # Mid-arena turf from Episode 1 (around z=+2) MUST be wiped to 0.0 so agent never hallucinates old ink!
    mid_iz, mid_ix = hippo.field_map.world_to_cell(0.0, 2.0)
    assert abs(float(hippo.field_map.surface_map[mid_iz, mid_ix])) < 1e-5, "Old match ink leaked into Episode 2!"

    # Switch to a brand-new unseen Stage 2 (`stage_id=2`) -> MUST start with clean UNKNOWN slate while keeping Stage 1 in bank!
    fake_ep3_stage2 = dict(fake_ep2_same_stage)
    fake_ep3_stage2["episode_id"] = 3
    fake_ep3_stage2["stage_id"] = 2
    hippo.step(fake_ep3_stage2, 1.0 / 60.0, respawn_atom=1)
    assert hippo.carried_over_this_episode is False and len(hippo.landmark_anchors) == 0, "Unseen Stage 2 failed to reset cleanly!"
    assert 1 in hippo.stage_schema_bank, "Stage 1 schema was lost when switching to Stage 2!"

    # Return to Stage 1 (`stage_id=1`) on Episode 4 -> MUST recall Stage 1 structural schema from bank!
    fake_ep4_back_to_stage1 = dict(fake_ep2_same_stage)
    fake_ep4_back_to_stage1["episode_id"] = 4
    fake_ep4_back_to_stage1["stage_id"] = 1
    hippo.step(fake_ep4_back_to_stage1, 1.0 / 60.0, respawn_atom=1)
    assert hippo.carried_over_this_episode is True and 11 in hippo.landmark_anchors, "Failed to recall Stage 1 schema from LRU bank!"

    # --- v2.4.0 MLS-Hippocampus 3D Overpass/Bridge, Vertical-Band Wall, Directed 3D A*, 3D LOF & C++/Python Parity ---
    import brain3d_spatial_timing as _bst_mod

    fmap_br = MultiLayerCognitiveFieldMap3D(
        world_min=np.array([-12.0, 0.0, -16.0], dtype=np.float32),
        world_max=np.array([12.0, 6.0, 16.0], dtype=np.float32),
        grid_n=48,
    )
    # 1. Populate full ground floor (Layer 0, y=0.0m, enemy ink on underpass cells)
    fmap_br.occ_layers[0, :, :] = MultiLayerCognitiveFieldMap3D.FREE
    fmap_br.elev_layers[0, :, :] = 0.0
    fmap_br.surface_layers[0, 20:27, 16:33] = -0.85  # Enemy ink under the bridge

    # 2. Populate elevated bridge deck (Layer 1, y=2.6m, friendly ink) directly ABOVE underpass (same x,z!)
    fmap_br.occ_layers[1, 20:27, 16:33] = MultiLayerCognitiveFieldMap3D.FREE
    fmap_br.elev_layers[1, 20:27, 16:33] = 2.60
    fmap_br.surface_layers[1, 20:27, 16:33] = 0.90  # Friendly ink on bridge top

    # 3. Build West access ramp (`ix=11..15, iz=22..24`) stepping 0.50m per cell up from 0.0m to 2.5m
    for r_step, r_ix in enumerate(range(11, 16)):
        fmap_br.occ_layers[1, 22:25, r_ix] = MultiLayerCognitiveFieldMap3D.FREE
        fmap_br.elev_layers[1, 22:25, r_ix] = 0.50 * float(r_step + 1)
        fmap_br.surface_layers[1, 22:25, r_ix] = 0.40

    assert fmap_br.has_multilayer_structure is True, "MLS bridge deck failed to register as multi-layer structure!"
    assert float(fmap_br.surface_layers[0, 23, 24]) < -0.50 and float(fmap_br.surface_layers[1, 23, 24]) > 0.50, (
        "Underpass and bridge-deck ink layers collided!"
    )

    # 4. Headroom check: 2.6m bridge passable underneath vs. 1.1m low overhang blocked
    assert fmap_br.has_headroom_at(0, 23, 24) is True, "2.6m bridge falsely rejected as insufficient headroom!"
    fmap_br.occ_layers[1, 10, 10] = MultiLayerCognitiveFieldMap3D.FREE
    fmap_br.elev_layers[1, 10, 10] = 1.10
    assert fmap_br.has_headroom_at(0, 10, 10) is False, "1.1m low overhang falsely allowed underpass!"
    fmap_br.occ_layers[1, 10, 10] = MultiLayerCognitiveFieldMap3D.UNKNOWN

    # 5. Vertical-band wall assimilation: agent standing on bridge (feet y=2.6m -> eye y=3.78m) looking at railing
    #    MUST wall Layer 1 ONLY (underpass at y=0.0m stays FREE!)
    rail_iz, rail_ix = 23, 28
    rail_xz = fmap_br.cell_to_world_xz(rail_iz, rail_ix)
    cam_pos_br = np.array([float(rail_xz[0]), 2.60, float(rail_xz[1]) - 2.0], dtype=np.float32)
    fov_rail = np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32)
    # Center pixels look straight +Z (`yaw=0, pitch=0`) at distance 2.0m (`norm_d = 1 - 2/18 = 0.8889`), vertical wall (`ny=0.0, sal=0.45`)
    fov_rail[6:10, 6:10, 0] = 1.0 - (2.0 / 18.0)
    fov_rail[6:10, 6:10, 2] = 0.0
    fov_rail[6:10, 6:10, 3] = 0.45
    for _ in range(3):
        fmap_br.integrate_first_person_frame(
            believed_pos=cam_pos_br,
            gaze_ypd=np.array([0.0, 0.0, 4.0], dtype=np.float32),
            fovea_patch=fov_rail,
            proprio=np.zeros(PROPRIO_DIM, dtype=np.float32),
            fovea_half_angle_deg=35.0,
            max_range_m=18.0,
            dt=1.0 / 60.0,
        )
    assert int(fmap_br.occ_layers[1, rail_iz, rail_ix]) == MultiLayerCognitiveFieldMap3D.WALL, (
        "Bridge railing wall failed to mark upper bridge layer WALL!"
    )
    assert int(fmap_br.occ_layers[0, rail_iz, rail_ix]) == MultiLayerCognitiveFieldMap3D.FREE, (
        "Bridge railing wall leaked downward and blocked the ground underpass!"
    )
    # Restore rail cell to FREE for clean A* benchmark below
    fmap_br.occ_layers[1, rail_iz, rail_ix] = MultiLayerCognitiveFieldMap3D.FREE
    fmap_br.wall_layers[1, rail_iz, rail_ix] = 0.0

    # 6. Directed 3D A* (Underpass -> Bridge Top via West Ramp, One-Way Drop-Down, & Cliff Rejection)
    under_xz = fmap_br.cell_to_world_xz(23, 24)
    br_goal_xz = fmap_br.cell_to_world_xz(23, 26)
    south_gnd_xz = fmap_br.cell_to_world_xz(16, 24)
    start_under_xyz = np.array([float(under_xz[0]), 0.0, float(under_xz[1])], dtype=np.float32)
    goal_bridge_xyz = np.array([float(br_goal_xz[0]), 2.60, float(br_goal_xz[1])], dtype=np.float32)
    start_bridge_xyz = np.array([float(under_xz[0]), 2.60, float(under_xz[1])], dtype=np.float32)
    goal_south_xyz = np.array([float(south_gnd_xz[0]), 0.0, float(south_gnd_xz[1])], dtype=np.float32)

    fmap_br._route_cache.clear()
    u_climb_cpp, nr_climb_cpp, ok_climb_cpp, wpy_climb_cpp = fmap_br.find_tactical_next_step_3d(
        start_under_xyz, goal_bridge_xyz, enforce_goal_y=True
    )
    assert ok_climb_cpp and float(u_climb_cpp[0]) < -0.35, (
        f"3D A* failed to route WEST toward ramp from underpass to bridge top (got dir={u_climb_cpp})"
    )

    fmap_br._route_cache.clear()
    u_drop_cpp, nr_drop_cpp, ok_drop_cpp, wpy_drop_cpp = fmap_br.find_tactical_next_step_3d(
        start_bridge_xyz, goal_south_xyz, enforce_goal_y=True
    )
    assert ok_drop_cpp and float(u_drop_cpp[1]) < -0.50, (
        f"3D A* failed to take one-way SOUTH drop-down from bridge to ground (got dir={u_drop_cpp})"
    )

    # 7. C++ DLL vs Pure-Python MLS Differential Parity Check!
    saved_native_lib = _bst_mod._NATIVE_LIB
    try:
        assert saved_native_lib is not None and hasattr(saved_native_lib, "ub3d_astar_tactical_step_mls"), (
            "Expected C++ native MLS kernels in fast_brain3d_kernels.dll!"
        )
        clr_cpp, surf_cpp = fmap_br.directional_clearance_and_surface(under_xz, ego_y=0.0)
        fmap_br._committed_frontier_cell = None
        fmap_br._committed_frontier_ticks = 0
        fmap_br._route_cache.clear()
        fr_cpp, fr_nd_cpp, _ = fmap_br.find_best_frontier_or_turf_target(under_xz, ego_y=0.0)

        _bst_mod._NATIVE_LIB = None
        fmap_br._route_cache.clear()
        u_climb_py, nr_climb_py, _, wpy_climb_py = fmap_br.find_tactical_next_step_3d(
            start_under_xyz, goal_bridge_xyz, enforce_goal_y=True
        )
        fmap_br._route_cache.clear()
        u_drop_py, nr_drop_py, _, wpy_drop_py = fmap_br.find_tactical_next_step_3d(
            start_bridge_xyz, goal_south_xyz, enforce_goal_y=True
        )
        clr_py, surf_py = fmap_br.directional_clearance_and_surface(under_xz, ego_y=0.0)
        fmap_br._committed_frontier_cell = None
        fmap_br._committed_frontier_ticks = 0
        fmap_br._route_cache.clear()
        fr_py, fr_nd_py, _ = fmap_br.find_best_frontier_or_turf_target(under_xz, ego_y=0.0)

        assert float(np.linalg.norm(u_climb_cpp - u_climb_py)) < 1e-3 and abs(wpy_climb_cpp - wpy_climb_py) < 1e-2, (
            f"C++/Py MLS A* climb parity mismatch: cpp={u_climb_cpp}/{wpy_climb_cpp} vs py={u_climb_py}/{wpy_climb_py}"
        )
        assert float(np.linalg.norm(u_drop_cpp - u_drop_py)) < 1e-3 and abs(wpy_drop_cpp - wpy_drop_py) < 1e-2, (
            f"C++/Py MLS A* drop parity mismatch: cpp={u_drop_cpp}/{wpy_drop_cpp} vs py={u_drop_py}/{wpy_drop_py}"
        )
        assert float(np.max(np.abs(clr_cpp - clr_py))) < 1e-4 and float(np.max(np.abs(surf_cpp - surf_py))) < 1e-4, (
            f"C++/Py MLS directional clearance parity mismatch: cpp={clr_cpp} vs py={clr_py}"
        )
        assert float(np.linalg.norm(fr_cpp - fr_py)) < 1e-3 and abs(fr_nd_cpp - fr_nd_py) < 1e-3, (
            f"C++/Py MLS frontier parity mismatch: cpp={fr_cpp}/{fr_nd_cpp} vs py={fr_py}/{fr_nd_py}"
        )
    finally:
        _bst_mod._NATIVE_LIB = saved_native_lib

    # 8. 3D Line-of-Fire: bridge deck slab MUST block underpass -> bridge-top ray, while underpass -> underpass is clear
    assert fmap_br.has_clear_line_of_fire_3d(start_under_xyz, goal_bridge_xyz, target_clearance_m=0.50) is False, (
        "3D LOF falsely shot through solid bridge deck slab!"
    )
    assert fmap_br.has_clear_line_of_fire_3d(
        np.array([float(under_xz[0]), 0.0, float(under_xz[1]) - 3.0], dtype=np.float32),
        np.array([float(under_xz[0]), 0.0, float(under_xz[1]) + 3.0], dtype=np.float32),
        target_clearance_m=0.50,
    ) is True, "3D LOF falsely blocked unobstructed underpass sightline!"

    # 9. Cliff rejection when ramp is removed: ground cannot teleport vertically up +2.6m onto isolated bridge
    fmap_br.occ_layers[1, 22:25, 11:16] = MultiLayerCognitiveFieldMap3D.UNKNOWN
    fmap_br._route_cache.clear()
    _, _, _, wpy_cliff = fmap_br.find_tactical_next_step_3d(
        np.array([float(under_xz[0]), 0.0, float(south_gnd_xz[1])], dtype=np.float32),
        goal_bridge_xyz,
        enforce_goal_y=True,
    )
    assert abs(wpy_cliff - 0.0) < 0.25, f"3D A* illegally teleported vertically up a 2.6m cliff (wp_y={wpy_cliff:.2f})!"

    # 10. 3-Layer Structural Schema Archive & Restore: preserves Layer 1 bridge deck while wiping dynamic ink!
    br_schema = fmap_br.export_structural_schema()
    fmap_br2 = MultiLayerCognitiveFieldMap3D(
        world_min=np.array([-12.0, 0.0, -16.0], dtype=np.float32),
        world_max=np.array([12.0, 6.0, 16.0], dtype=np.float32),
        grid_n=48,
    )
    fmap_br2.restore_structural_schema_for_new_episode(br_schema, np.array([0.0, 0.0, -10.0], dtype=np.float32))
    assert int(fmap_br2.occ_layers[1, 23, 24]) == MultiLayerCognitiveFieldMap3D.FREE and abs(float(fmap_br2.elev_layers[1, 23, 24]) - 2.60) < 0.05, (
        "3-Layer schema carryover lost Layer 1 bridge deck geometry!"
    )
    assert abs(float(fmap_br2.surface_layers[1, 23, 24])) < 1e-5, "3-Layer schema carryover leaked old bridge ink!"

    # 11. Unity Flat-Stage Eye-Height Regression Guard (feet=0.0m, eye=+1.18m standing / +0.42m submerged):
    #     MUST produce ZERO phantom Layer-1 cells, exact 0.00m floor elevation, clean wall detours to elevated
    #     BlitzCore/Pedestal goals, and ZERO wall-spraying (`VERB_RELEASE_PLACE`) when a wall sits < 1.5m ahead!
    fm_flat = MultiLayerCognitiveFieldMap3D(
        world_min=np.array([-12.0, 0.0, -16.0], dtype=np.float32),
        world_max=np.array([12.0, 6.0, 16.0], dtype=np.float32),
        grid_n=48,
    )
    th_f = math.tan(math.radians(35.0))
    uf_g, vf_g = np.meshgrid(np.linspace(-th_f, th_f, FOVEA_W, dtype=np.float32), np.linspace(th_f, -th_f, FOVEA_H, dtype=np.float32))
    cp_f, sp_f = math.cos(-0.20), math.sin(-0.20)
    fwd_f = np.array([0.0, sp_f, cp_f], dtype=np.float32)
    right_f = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up_f = np.cross(fwd_f, right_f).astype(np.float32)
    dirs_f = fwd_f[None, None, :] + uf_g[:, :, None] * right_f[None, None, :] + vf_g[:, :, None] * up_f[None, None, :]
    dirs_f /= np.maximum(1e-6, np.linalg.norm(dirs_f, axis=-1, keepdims=True))
    fov_flat = np.zeros((FOVEA_H, FOVEA_W, FOVEA_C), dtype=np.float32)
    for rr in range(FOVEA_H):
        for cc in range(FOVEA_W):
            dy_f = float(dirs_f[rr, cc, 1])
            if dy_f < -0.05:
                df = (0.0 - 1.18) / dy_f
                if 0.3 < df < 18.0:
                    fov_flat[rr, cc, 0] = 1.0 - df / 18.0
                    fov_flat[rr, cc, 2] = 1.0
                    fov_flat[rr, cc, 3] = 0.78
    prop_stand = np.zeros(PROPRIO_DIM, dtype=np.float32)
    prop_stand[PROPRIO_IDX_SURFACE_POSTURE] = 0.72  # Standing human on friendly ink (eye = +1.18m)
    for sz_w in np.linspace(-8.0, 4.0, 12):
        fm_flat.integrate_first_person_frame(
            np.array([0.0, 0.0, float(sz_w)], dtype=np.float32),
            np.array([0.0, -0.20, 6.0], dtype=np.float32),
            fov_flat, prop_stand, 35.0, 18.0, 1.0 / 60.0,
        )
    assert fm_flat.has_multilayer_structure is False, "Unity flat-floor rays falsely spawned phantom Layer-1 cells!"
    free_l0 = fm_flat.occ_layers[0] == MultiLayerCognitiveFieldMap3D.FREE
    assert int(np.sum(free_l0)) > 150 and float(np.max(np.abs(fm_flat.elev_layers[0][free_l0]))) < 0.05, (
        f"Unity flat-floor elevation drifted off 0.0m: max_abs={float(np.max(np.abs(fm_flat.elev_layers[0][free_l0]))):.3f}"
    )
    iz_bw, ix_bw = fm_flat.world_to_cell(0.0, -2.0)
    fm_flat.occ_layers[0, iz_bw, ix_bw - 5 : ix_bw + 6] = MultiLayerCognitiveFieldMap3D.WALL
    u_ped_f, _, _, _ = fm_flat.find_tactical_next_step_3d(
        np.array([0.0, 0.0, -4.0], dtype=np.float32),
        np.array([0.0, 1.35, 10.0], dtype=np.float32),
        enforce_goal_y=True,
    )
    assert abs(float(u_ped_f[0])) > 0.25, f"A* failed to detour around wall to y=1.35m pedestal: dir={u_ped_f}"
    # Wall-shooting guard: standing 1.0m south of solid wall facing occluded BlitzCore north of wall -> M2/M1/M0 must NOT shoot wall!
    iz_near_w, ix_near_w = fm_flat.world_to_cell(0.0, -2.0)
    ego_near_w = np.array([0.0, 0.0, -3.0], dtype=np.float32)
    ent_occ = np.zeros((MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
    ent_occ[0] = [100.0, 0.0, 0.65, 0.5, 0.0, 0.0, 0.0, 1.2, float(SemanticTag.PRIMARY_OBJECTIVE), 0.95]
    prop_ammo = np.zeros(PROPRIO_DIM, dtype=np.float32)
    prop_ammo[PROPRIO_IDX_RESOURCE_CARRIER] = 0.80
    mc_occ = compute_universal_memory_compass(ego_near_w, ent_occ, 1, prop_ammo, fm_flat, get_task_profile("turf_objective"))
    _, verbs_occ = propose_universal_3d_candidates(
        ego_near_w, ent_occ, 1, prop_ammo, mc_occ, fm_flat,
        np.zeros(3, dtype=np.float32), np.array([0.0, -0.1, 6.0], dtype=np.float32),
        (-12.0, 0.0, -16.0), (12.0, 6.0, 16.0), get_task_profile("turf_objective"),
    )
    assert int(verbs_occ[CAND_IDX_STRAFE_RIGHT_ENGAGE]) != VERB_RELEASE_PLACE, (
        "M2 shot ink directly into solid wall occluding BlitzCore!"
    )

    print("[PASS] Stage 3: 3D MLS-Hippocampus (L=3 Overpass/Underpass, Vertical-Band Walls, Directed 3D A*, 3D LOF, C++/Py Parity, Unity Eye-Height Flat-Stage & Wall-Fire Guards), Respawn Continuity, Schema Bank & Lead-Aim Verified.")

    # --- STAGE 4, 5 & 6 inside TemporaryDirectory (Zero residual files!) ---
    with tempfile.TemporaryDirectory() as tmp_d:
        cfg_live = Brain3DConfig(
            task_profile="turf_objective",
            policy_mode="dagger",
            anneal_transitions=120,
            sleep_epochs_per_episode=3,
            save_weights_path=os.path.join(tmp_d, "live_test_brain.pt"),
            metrics_out_path=os.path.join(tmp_d, "live_metrics.json"),
            work_dir=tmp_d,
        )
        live_summary = run_universal_brain_3d_orchestrator(cfg_live, env_backend="builtin_3d", duration_sec=4.5)
        assert live_summary["ok"] is True
        assert live_summary["barrier1_parent_zero_torch"] is True
        assert live_summary["crc_mismatches"] == 0
        assert live_summary["physics_ticks"] >= 40
        assert live_summary["cog_slot_ctx_norm"] > 0.05 and live_summary["cog_proto_embed_norm"] > 0.05, (
            f"COGNITIVE3D_DTYPE failed to carry live slot_ctx64/proto_embed: {live_summary['cog_slot_ctx_norm']:.4f}, {live_summary['cog_proto_embed_norm']:.4f}"
        )
        assert os.path.isfile(cfg_live.save_weights_path)
        print(
            f"[PASS] Stage 4: 7-Process Live Arena Verified (Ticks={live_summary['physics_ticks']}, "
            f"Turf={live_summary['peak_friendly_turf_ratio']:.2f}, Phi_G={live_summary['phi_geometric_bits']:.2f}b, "
            f"CRC=0, Speech='{live_summary['inner_speech_sample']}')."
        )

        ctx = mp.get_context("spawn")
        q_out = ctx.Queue()
        p_s56 = ctx.Process(target=_gpu_isolated_stage5_and_6_worker, args=(tmp_d, q_out))
        p_s56.start()
        res_s56 = q_out.get(timeout=30.0)
        p_s56.join(timeout=5.0)

        assert res_s56["plan_a_max_q_diff"] == 0.0, f"Plan-A violated: max|Q_on-Q_off|={res_s56['plan_a_max_q_diff']}"
        assert res_s56["broca_bias_abs_max"] == 0.0 and -1.01 <= res_s56["broca_align_cos"] <= 1.01, (
            f"Broca live concept grounding check failed: cos={res_s56['broca_align_cos']}, bias={res_s56['broca_bias_abs_max']}"
        )
        assert res_s56["chosen_verb_under_ambush"] != VERB_IDLE_OBSERVE, "Agent froze under exposed ambush!"
        assert res_s56["veto_triggered"] is True
        assert not res_s56["missing_grad_params"], f"Missing gradients in core models: {res_s56['missing_grad_params']}"
        assert not res_s56["nonfinite_grad_params"], f"Non-finite gradients: {res_s56['nonfinite_grad_params']}"
        assert math.isfinite(res_s56["train_loss"]) and math.isfinite(res_s56["sleep_mean_loss"])
        assert res_s56["gwt_norm_mean"] > 0.95, f"Sleep S-4 decayed LayerNorm weight unexpectedly: {res_s56['gwt_norm_mean']}"
        assert res_s56["infonce_pos_cos"] - res_s56["infonce_neg_cos"] > 0.35 and res_s56["infonce_neg_cos"] < 0.45, (
            f"Concept grounder collapsed: pos={res_s56['infonce_pos_cos']:.3f}, neg={res_s56['infonce_neg_cos']:.3f}"
        )
        assert res_s56["slot_mil_fg_minus_bg"] > 0.25, (
            f"Slot-MIL foreground-vs-Slot0-BG grounding failed: diff={res_s56['slot_mil_fg_minus_bg']:.3f}"
        )
        assert res_s56["vis_pred_surp_active"] > 0.0 and res_s56["self_surp_active"] > 0.0 and 0.0 < res_s56["ign_active"] < 1.0, (
            f"Closed-loop predictive/self/ignition signals inactive: vis={res_s56['vis_pred_surp_active']:.4f}, "
            f"self={res_s56['self_surp_active']:.4f}, ign={res_s56['ign_active']:.4f}"
        )
        assert res_s56["nan_rollback_count"] == 2, f"Expected 2 emergency rollbacks, got {res_s56['nan_rollback_count']}"
        assert res_s56["opt_state_after_nan"] == 0 and res_s56["opt_state_after_qspike"] == 0
        assert res_s56["nan_restored_ok"] is True and res_s56["qspike_bias_restore_err"] < 1e-6
        assert math.isfinite(res_s56["clean_loss_after_rb"]) and res_s56["clean_loss_after_rb"] > 0.0
        print(
            f"[PASS] Stage 5: Plan-A Motor Isolation (`max|Q_on - Q_off| == {res_s56['plan_a_max_q_diff']:.6f}`), "
            f"Anti-Freeze Veto (`chosen=M{res_s56['chosen_under_ambush']}`), Full 11-Model Gradient Flow (0 missing), "
            f"InfoNCE (`pos={res_s56['infonce_pos_cos']:.2f}/neg={res_s56['infonce_neg_cos']:.2f}`), "
            f"NaN/Q-Spike 100% Rollback (`rb={res_s56['nan_rollback_count']}`) & Safe Sleep S-4 (`gwt_norm={res_s56['gwt_norm_mean']:.4f}`) Verified."
        )

        assert res_s56["depth_shape"] == [16, 16, 4] and res_s56["depth_calib_steps"] == 6
        assert res_s56["ckpt_meta_schema"] == "universal_brain_3d_v2"
        print("[PASS] Stage 6: Stereo Retinotopic Depth Calibration & `.meta.json` Checkpoint Contract Verified.")

        # --- STAGE 7: Engineering, RL Temporal Alignment, Socket Framing & POMDP/Shield Audit ---
        assert res_s56["replay_count_after_16"] == 16 and res_s56["chunk4_count_after_16"] == 10, (
            f"N-step/Chunk4 count mismatch: replay={res_s56['replay_count_after_16']}, chunk4={res_s56['chunk4_count_after_16']}"
        )
        assert res_s56["strat_tf_order_diff"] > 1e-5, (
            f"StrategicTransformer remained permutation-invariant: diff={res_s56['strat_tf_order_diff']}"
        )
        assert res_s56["strat_tf_is_toplevel"] is True, "PyTorch models should be clean top-level classes!"

        # Verify BasalGanglia `opportunities_caught` increments AT MOST ONCE per epoch!
        bg_audit = BasalGanglia3DTimingEngineV2(Brain3DConfig(timing_mode=TIMING_MODE_CAUTIOUS))
        for k_bg in range(25):
            bg_audit.step(
                episode_id=1, action_epoch=1, can_commit_now=True, chosen_cand_idx=2, s1_fast_cand_idx=0,
                chosen_verb=VERB_RELEASE_PLACE, q_chosen=0.6, survival_prob=0.85, scene_opportunity_prob=0.60,
                local_kinetic_risk=0.25, believed_scene_speed=2.0, mean_fog=0.5, saccade_hold_active=False,
                respawn_event_flag=False, coach_brake=False, in_refuge=True, tank_level=0.40, hazard_level=0.20,
                step_reward=0.0, dt=1.0 / 60.0,
            )
        assert bg_audit.opportunities_caught == 1, f"BG opportunities_caught multi-increment bug: {bg_audit.opportunities_caught}"

        # Verify `_sendall_nonblocking_safe` survives `BlockingIOError` without dropping socket!
        class _DummyFullNonBlockingSocket:
            def send(self, _mv):
                raise BlockingIOError("Simulated transient TCP send buffer full")

        sent_ok, fatal_d = _sendall_nonblocking_safe(_DummyFullNonBlockingSocket(), b"UBNT_TEST", timeout_s=0.01)  # type: ignore[arg-type]
        assert sent_ok is False and fatal_d is False, "BlockingIOError falsely triggered fatal socket disconnect!"

        # Verify POMDP `project_pomdp_proprio` eliminates ground-truth `proprio[0:3]` leak & `SafetyShield` toggle works!
        raw_gt_prop = np.zeros(PROPRIO_DIM, dtype=np.float32)
        raw_gt_prop[0:3] = [0.99, 0.99, 0.99]  # Fake leaked ground-truth corner
        raw_gt_prop[PROPRIO_IDX_HAZARD] = 0.60
        raw_gt_prop[PROPRIO_IDX_SURFACE_POSTURE] = 0.30
        pomdp_p = project_pomdp_proprio(
            raw_gt_prop, np.array([0.0, 1.5, 0.0], dtype=np.float32), (-12.0, 0.0, -16.0), (12.0, 6.0, 16.0), Brain3DConfig(strict_pomdp_observation=True)
        )
        assert np.allclose(pomdp_p[0:3], [0.50, 0.25, 0.50]), f"POMDP proprio projection failed: {pomdp_p[0:3]}"
        c_verbs_test = np.array([1, 1, 1, 1, VERB_EVADE_HAZARD, 1, 1, VERB_IDLE_OBSERVE], dtype=np.uint8)
        assert apply_s1_safety_shield(7, c_verbs_test, pomdp_p, Brain3DConfig(enable_safety_shield=True)) == CAND_IDX_EVADE_REFUGE
        assert apply_s1_safety_shield(7, c_verbs_test, pomdp_p, Brain3DConfig(enable_safety_shield=False)) == 7

        # Verify Oizumi et al. (2016, PNAS) Geometric Integrated Information `Phi_G`:
        #   (1) Pure common instantaneous noise with diagonal `A` (zero cross-module causal links) => `Phi_G ~ 0`
        #   (2) Block-disconnected `{0,1} | {2,3,4}` causal dynamics => `Phi_G ~ 0` & exact MIP cut `0b00011 == 3`
        #   (3) Irreducible 5-module cyclic causal coupling => `Phi_G > 0.20 bits`
        rng_phi = np.random.default_rng(20261121)
        hist_common_noise = []
        x_cn = np.zeros(5, dtype=np.float64)
        for _ in range(40):
            shared_flash = float(rng_phi.normal(0.0, 0.85))
            x_cn = 0.72 * x_cn + shared_flash + rng_phi.normal(0.0, 0.18, size=5)
            hist_common_noise.append(x_cn.copy())
        phi_cn, _ = compute_oizumi_phi_g_2016(hist_common_noise)
        assert phi_cn < 0.04, f"Oizumi Phi_G falsely inflated by equal-time common noise: {phi_cn:.4f}b"

        a_split = np.array([
            [0.35, 0.58, 0.00, 0.00, 0.00],
            [-0.55, 0.35, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.35, 0.56, 0.00],
            [0.00, 0.00, 0.00, 0.35, 0.56],
            [0.00, 0.00, -0.54, 0.00, 0.35],
        ], dtype=np.float64)
        hist_split = []
        x_sp = np.zeros(5, dtype=np.float64)
        for _ in range(48):
            x_sp = a_split @ x_sp + rng_phi.normal(0.0, 0.35, size=5)
            hist_split.append(x_sp.copy())
        phi_sp, mask_sp = compute_oizumi_phi_g_2016(hist_split)
        assert phi_sp < 0.05 and mask_sp == 0x03, f"Oizumi Phi_G failed to recover (0,1)|(2,3,4) MIP cut: phi={phi_sp:.4f}b, mask={mask_sp}"

        a_ring = np.array([
            [0.32, 0.54, 0.00, 0.00, -0.28],
            [-0.25, 0.30, 0.55, 0.00, 0.00],
            [0.00, -0.24, 0.32, 0.54, 0.00],
            [0.00, 0.00, -0.25, 0.30, 0.55],
            [0.54, 0.00, 0.00, -0.24, 0.32],
        ], dtype=np.float64)
        hist_ring = []
        x_rg = np.zeros(5, dtype=np.float64)
        for _ in range(45):
            x_rg = a_ring @ x_rg + rng_phi.normal(0.0, 0.35, size=5)
            hist_ring.append(x_rg.copy())
        phi_rg, _ = compute_oizumi_phi_g_2016(hist_ring)
        assert phi_rg > 0.22, f"Oizumi Phi_G too low on irreducible 5-module causal loop: {phi_rg:.4f}b"

        # Verify v2.3.2 O(1) Fractional Calculus Kernels (`Barrier 1` Zero-PyTorch):
        #   (1) Mittag-Leffler heavy tail (`alpha=0.38`) > exponential tail (`alpha=0.92`) at long `u=4.5`
        #   (2) Caputo `D^alpha(const) == 0.0`, calibrated unit ramp `D^alpha(t)|_{t=1s} ~= 1/Gamma(2-alpha)`,
        #       and high-frequency strafe juke attenuation vs `D^1`
        #   (3) Basal Ganglia proactive rising-hazard escape vs subsiding-hazard counterattack asymmetry
        ml_long_heavy = eval_mittag_leffler_survival(4.5, 1.0, alpha=0.38)
        ml_long_exp = eval_mittag_leffler_survival(4.5, 1.0, alpha=0.92)
        assert eval_mittag_leffler_survival(0.0, 1.0, alpha=0.52) == 1.0
        assert ml_long_heavy > ml_long_exp * 3.0, (
            f"Mittag-Leffler heavy tail failed: alpha0.38={ml_long_heavy:.4f} vs alpha0.92={ml_long_exp:.4f}"
        )

        fdiff = CaputoFractionalDiffO1(dim=1, alpha=0.55)
        for _ in range(10):
            assert abs(fdiff.step_scalar(0.42, 1.0 / 60.0)) < 1e-7, "Caputo derivative of constant must be exact 0!"
        fdiff.reset(0.0)
        val_1s = 0.0
        for step_r in range(1, 61):
            val_1s = fdiff.step_scalar(step_r / 60.0, 1.0 / 60.0)
        expected_1s = 1.0 / math.gamma(2.0 - 0.55)
        assert abs(val_1s - expected_1s) < 0.06, f"Caputo unit-ramp calibration off: got {val_1s:.4f}, expected {expected_1s:.4f}"

        # Cerebellar Mittag-Leffler fractional velocity low-pass filter checks:
        # (a) High-frequency strafe-juke overshoot damping AND (b) exact 0% constant-velocity steady-state over-lead!
        cereb_juke = Cerebellar3DKinematicPredictorV2(Brain3DConfig(task_profile="turf_objective", frac_memory_alpha=0.45))
        ent_buf = np.zeros((MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
        lead_xs_frac: List[float] = []
        raw_extrap_xs: List[float] = []
        v_proj_j = max(4.0, float(cereb_juke.profile.projectile_speed_mps))
        for tk in range(24):
            t_s = tk / 60.0
            omega = 22.0  # Fast ~3.5Hz left-right strafe juke
            px_j = 1.2 * math.sin(omega * t_s)
            vx_j = 1.2 * omega * math.cos(omega * t_s)
            ent_buf[0] = [101.0, px_j, 1.0, 8.0, vx_j, 0.0, 0.0, 0.5, float(SemanticTag.OPPONENT_AGENT), 0.95]
            ld_j, _, _, _ = cereb_juke.predict_lead_and_crossfire(np.array([0.0, 1.0, 0.0], dtype=np.float32), ent_buf, 1, dt=1.0 / 60.0)
            if tk >= 8:
                lead_xs_frac.append(abs(float(ld_j[0])))
                raw_extrap_xs.append(abs(px_j + vx_j * (8.0 / v_proj_j)))
        assert float(np.mean(lead_xs_frac)) < float(np.mean(raw_extrap_xs)) * 0.80, (
            f"Cerebellar fractional low-pass failed to damp strafe-juke overshoot: frac={np.mean(lead_xs_frac):.3f} vs raw={np.mean(raw_extrap_xs):.3f}"
        )
        # (b) Constant-velocity linear tracking at t = 3.0s must have < 1% steady-state over-lead!
        cereb_const = Cerebellar3DKinematicPredictorV2(Brain3DConfig(task_profile="turf_objective", frac_memory_alpha=0.52))
        v_true_x = 4.0
        for tk in range(180):
            t_s = tk / 60.0
            px_c = -6.0 + v_true_x * t_s
            ent_buf[0] = [202.0, px_c, 1.0, 8.0, v_true_x, 0.0, 0.0, 0.5, float(SemanticTag.OPPONENT_AGENT), 0.95]
            ld_c, _, _, _ = cereb_const.predict_lead_and_crossfire(np.array([px_c, 1.0, 0.0], dtype=np.float32), ent_buf, 1, dt=1.0 / 60.0)
        # Exact ballistic lead at dist=8.0m with v_proj from profile:
        v_p = max(4.0, float(cereb_const.profile.projectile_speed_mps))
        t_hit_ex = 8.0 / v_p
        for _ in range(2):
            t_hit_ex = math.hypot(v_true_x * t_hit_ex, 8.0) / v_p
        exact_lead_x = px_c + v_true_x * t_hit_ex
        assert abs(float(ld_c[0]) - exact_lead_x) < 0.02, (
            f"Cerebellar constant-velocity over-lead detected: got {ld_c[0]:.4f} vs exact {exact_lead_x:.4f}"
        )

        # Basal Ganglia rising vs subsiding fractional danger asymmetry at identical instantaneous hazard=0.36:
        bg_rise = BasalGanglia3DTimingEngineV2(Brain3DConfig())
        bg_fall = BasalGanglia3DTimingEngineV2(Brain3DConfig())
        for k_h in range(12):
            h_r = 0.05 + (0.31 * k_h / 11.0)
            h_f = 0.72 - (0.36 * k_h / 11.0)
            res_r = bg_rise.step(
                episode_id=1, action_epoch=1, can_commit_now=True, chosen_cand_idx=2, s1_fast_cand_idx=2,
                chosen_verb=VERB_RELEASE_PLACE, q_chosen=0.5, survival_prob=0.80, scene_opportunity_prob=0.35,
                local_kinetic_risk=h_r * 0.6, believed_scene_speed=2.0, mean_fog=0.3, saccade_hold_active=False,
                respawn_event_flag=False, coach_brake=False, in_refuge=True, tank_level=0.75, hazard_level=h_r,
                step_reward=0.0, dt=1.0 / 60.0,
            )
            res_f = bg_fall.step(
                episode_id=1, action_epoch=1, can_commit_now=True, chosen_cand_idx=2, s1_fast_cand_idx=2,
                chosen_verb=VERB_RELEASE_PLACE, q_chosen=0.5, survival_prob=0.80, scene_opportunity_prob=0.35,
                local_kinetic_risk=h_f * 0.6, believed_scene_speed=2.0, mean_fog=0.3, saccade_hold_active=False,
                respawn_event_flag=False, coach_brake=False, in_refuge=True, tank_level=0.75, hazard_level=h_f,
                step_reward=0.0, dt=1.0 / 60.0,
            )
        assert res_r["stn_brake"] > res_f["stn_brake"] and res_f["go_drive"] > res_r["go_drive"], (
            f"BG fractional hazard asymmetry failed: rise(stn={res_r['stn_brake']:.3f},go={res_r['go_drive']:.3f}) "
            f"vs fall(stn={res_f['stn_brake']:.3f},go={res_f['go_drive']:.3f})"
        )

        # Verify v2.4.1 Adaptive & Periodic Exploration Scheduler (Zero-Impact in Inference & Combat, Active on Collapse/Pulse):
        exp_sched = AdaptiveExplorationScheduler3D(seed=123, period_episodes=5)
        exp_sched.set_external_boost(0.65)
        b_inf, o_inf = exp_sched.step(trainable=False, episode_id=1, exposed_threat=False, stagnation_level=0.8, dt=0.1)
        assert b_inf == 0.0 and o_inf == -1, f"Exploration scheduler leaked into inference: boost={b_inf}, opt={o_inf}"
        b_cbt, o_cbt = exp_sched.step(trainable=True, episode_id=1, exposed_threat=True, stagnation_level=0.8, dt=0.1)
        assert b_cbt == 0.0 and o_cbt == -1, f"Exploration scheduler distorted active combat: boost={b_cbt}, opt={o_cbt}"
        b_tr, o_tr = exp_sched.step(trainable=True, episode_id=1, exposed_threat=False, stagnation_level=0.0, dt=0.1)
        assert b_tr >= 0.55 and o_tr in AdaptiveExplorationScheduler3D.TACTICAL_EXPLORE_POOL, (
            f"Exploration scheduler failed warm-restart pulse: boost={b_tr}, opt={o_tr}"
        )
        # Carrier-aware exploration: holding BlitzCore restricts tactical option pool strictly to forward push (M0/M3)!
        b_car, o_car = exp_sched.step(
            trainable=True, episode_id=1, exposed_threat=False, stagnation_level=0.0, dt=0.1, carrying_objective=True
        )
        assert o_car in (-1, CAND_IDX_OBJECTIVE_ADVANCE, CAND_IDX_FLANK_DETOUR) and b_car <= b_tr * 0.55, (
            f"Carrier exploration pulled BlitzCore carrier away from goal: boost={b_car}, opt={o_car}"
        )
        # v2.4.2 High-entropy gate: an already near-uniform random policy (`ent_ema >= 0.82`) must suppress boost!
        exp_sched_hi = AdaptiveExplorationScheduler3D(seed=123, period_episodes=5)
        exp_sched_hi.set_external_boost(0.65)
        for _ in range(40):
            exp_sched_hi.record_choice(0, 0.88)
        b_hi, o_hi = exp_sched_hi.step(trainable=True, episode_id=1, exposed_threat=False, stagnation_level=0.0, dt=0.1)
        assert b_hi <= 0.05 and o_hi == -1, f"High-entropy policy should suppress exploration boost, got boost={b_hi}, opt={o_hi}"
        # Sharp Q-values where baseline `explore_boost=0.0` collapses to argmax must sample non-top1 under boost!
        q_sharp = np.array([2.20, 1.45, 1.35, 1.50, 0.20, 1.40, 1.30, -0.50], dtype=np.float32)
        pi_base = np.exp((q_sharp - np.max(q_sharp)) / 0.30)
        pi_base /= np.sum(pi_base)
        pi_boost = np.exp((q_sharp - np.max(q_sharp)) / (0.30 * (1.0 + 0.85 * b_tr)))
        pi_boost /= np.sum(pi_boost)
        base_picks = {select_policy_candidate(q_sharp, pi_base, trainable=True, rng_seed_val=100 + k, explore_boost=0.0) for k in range(40)}
        boost_picks = {select_policy_candidate(q_sharp, pi_boost, trainable=True, rng_seed_val=100 + k, explore_boost=b_tr) for k in range(40)}
        assert len(base_picks) == 1 and len(boost_picks) >= 3, (
            f"Exploration boost failed to unlock sharp-Q diversity: base={base_picks}, boost={boost_picks}"
        )

        print(
            "[PASS] Stage 7: N-Step 1s/3s Separation, Multi-Slot Isolation, Efference Sync, Causal PosEmb, "
            f"Oizumi-2016 Phi_G (`noise={phi_cn:.3f}b`, `split={phi_sp:.3f}b/mask={mask_sp}`, `ring={phi_rg:.2f}b`), "
            f"Fractional Calculus v2.3.2 (`ML={ml_long_heavy:.2f}>{ml_long_exp:.2f}`, `D^a={val_1s:.2f}`), "
            f"Adaptive Exploration v2.4.1 (`picks={len(base_picks)}->{len(boost_picks)}`), "
            "Non-Blocking TCP Survival, BG Single-Count & POMDP/SafetyShield Verified."
        )

    assert "torch" not in sys.modules
    print("=" * 78)
    print("  ALL 7 VERIFICATION STAGES PASSED WITH ZERO ERRORS & ZERO TEST RESIDUE!")
    print("=" * 78)
    return True


def _gpu_isolated_world_model_probe_worker(
    load_weights_path: str,
    seed: int,
    tmp_dir: str,
    out_queue: mp.Queue,
) -> None:
    """
    Isolated single-GPU worker (`Barrier 1` safe) that quantitatively verifies the 2-layer
    predictive World Model (`CategoricalRSSM3D` + `ObjectSlotPredictiveCortex3D`):
      1. `UBWM` (`904B`) wire CRC32 round-trip integrity.
      2. Temporal `t -> t+1` visual/depth forecasting accuracy (trained vs untrained baseline).
      3. Action-conditioned counterfactual sensitivity (`a_true` vs shuffled `a_wrong` + 8-branch 3-step spread).
      4. Surprise event responsiveness (`KL` + pixel error spike upon mid-episode discontinuity/ambush).
    """
    cfg = Brain3DConfig(
        task_profile="turf_objective",
        enable_learning=True,
        sleep_epochs_per_episode=6,
        load_weights_path=load_weights_path,
        seed=int(seed),
    )
    eng = WholeBrainNeuralEngineWrapper(cfg)
    arena = StandaloneTactical3DArena(cfg)
    hippo = EntorhinalHippocampal3DEngineV2(cfg)
    cereb = Cerebellar3DKinematicPredictorV2(cfg)
    profile = get_task_profile(cfg.task_profile)
    dt = 1.0 / 60.0

    def _collect_conscious_rollout(n_steps: int, inject_ambush_shock_at: int = -1) -> List[Dict[str, Any]]:
        arena.reset_episode()
        traj: List[Dict[str, Any]] = []
        act_pose = np.zeros(CONT_POSE_DIM, dtype=np.float32)
        act_verb = VERB_APPROACH_HOVER
        gaze = np.array([0.0, -0.15, 6.0], dtype=np.float32)
        vent_prev: Dict[str, Any] = {}
        respawn_seq = 0
        for step_k in range(n_steps):
            is_shock = (step_k == inject_ambush_shock_at)
            if is_shock:
                # Sudden unannounced ambush/knockback shock (without `respawn_flag` clearing `prev_pred_vis8`!):
                # paint enemy ink right in front and snap gaze toward nearby wall/threat!
                gaze = np.array([1.45, 0.22, 2.5], dtype=np.float32)
                arena._paint_disc(float(arena.self_pos[0] + 2.0), float(arena.self_pos[2]), 3.2, -1.0)
            obs = None
            any_resp = False
            for _ in range(4):
                obs = arena.step(act_pose, act_verb, True, gaze, dt)
                if obs.get("respawn_flag", False):
                    any_resp = True
                if obs["episode_done"]:
                    arena.reset_episode()
            assert obs is not None
            if any_resp:
                obs["respawn_flag"] = True
                respawn_seq += 1
            vent = derive_ventral_fallback_from_dorsal_16(
                obs["fovea_patch"], yaw_pitch=obs["self_yaw_pitch"], prev_state=vent_prev, episode_id=int(obs["episode_id"])
            )
            sp_out = hippo.step(obs, dt * 4.0, ventral_override=vent, respawn_atom=respawn_seq)
            lead_xyz, _, _, _ = cereb.predict_lead_and_crossfire(
                sp_out["believed_self_pos"], sp_out["believed_entities"], sp_out["believed_count"]
            )
            pomdp_prop = project_pomdp_proprio(
                obs["proprio"], sp_out["believed_self_pos"], cfg.world_min, cfg.world_max, cfg
            )
            mc24 = compute_universal_memory_compass(
                sp_out["believed_self_pos"], sp_out["believed_entities"], sp_out["believed_count"], pomdp_prop, hippo.field_map, profile
            )
            c_poses, c_verbs = propose_universal_3d_candidates(
                sp_out["believed_self_pos"],
                sp_out["believed_entities"],
                sp_out["believed_count"],
                pomdp_prop,
                mc24,
                hippo.field_map,
                lead_xyz,
                sp_out["active_gaze_ypd"],
                cfg.world_min,
                cfg.world_max,
                profile,
            )
            traj.append({
                "episode_id": int(obs["episode_id"]),
                "physics_tick": int(obs["physics_tick"]),
                "respawn_flag": bool(obs["respawn_flag"]),
                "shock_event": bool(is_shock),
                "step_reward": float(obs["last_step_reward"]),
                "cum_score": float(obs["cumulative_score"]),
                "hazard": float(obs["hazard_level"]),
                "fovea_patch": obs["fovea_patch"].copy(),
                "ventral_patch": vent.copy(),
                "proprio": pomdp_prop.copy(),
                "mem_compass": mc24.copy(),
                "mec_grid_code": sp_out["mec_grid_code"].copy(),
                "hd_ring_code": sp_out["hd_ring_code"].copy(),
                "believed_self_pos": sp_out["believed_self_pos"].copy(),
                "cand_poses": c_poses.copy(),
                "cand_verbs": c_verbs.copy(),
            })
            # Smooth consistent approach during calm window (steps 4..26), diverse exploration after shock
            pick_idx = 0 if (4 <= step_k < 27) else int(step_k % 5)
            act_pose = c_poses[pick_idx].copy()
            act_pose[5] = 0.80
            act_verb = int(c_verbs[pick_idx])
        return traj

    eval_traj = _collect_conscious_rollout(44, inject_ambush_shock_at=28)

    # Measure baseline untrained random-init world model error first (if no external checkpoint loaded)
    rand_cfg = Brain3DConfig(task_profile="turf_objective", enable_learning=False, seed=int(seed) + 999)
    rand_eng = WholeBrainNeuralEngineWrapper(rand_cfg)

    def _eval_engine_on_traj(target_eng: WholeBrainNeuralEngineWrapper, seq_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        target_eng._agent_states.clear()
        vis_maes: List[float] = []
        depth_maes_m: List[float] = []
        wrong_act_maes: List[float] = []
        cf_spreads: List[float] = []
        calm_surp: List[float] = []
        event_surp: List[float] = []
        last_ubwm_bytes: Optional[bytes] = None

        torch = target_eng.torch
        for t_idx in range(len(seq_data) - 1):
            cur = seq_data[t_idx]
            nxt = seq_data[t_idx + 1]
            req = {
                "slot_id": 0,
                "episode_id": cur["episode_id"],
                "fovea_patch": cur["fovea_patch"],
                "ventral_patch": cur["ventral_patch"],
                "proprio": cur["proprio"],
                "mem_compass": cur["mem_compass"],
                "mec_grid_code": cur["mec_grid_code"],
                "hd_ring_code": cur["hd_ring_code"],
                "believed_self_pos": cur["believed_self_pos"],
                "cand_poses": cur["cand_poses"],
                "cand_verbs": cur["cand_verbs"],
                "enable_learning": False,
            }
            out = target_eng.infer_conscious_gwt_batch([req])[0]
            chosen_k = 0 if (4 <= t_idx < 27) else int(t_idx % 5)
            cf_true = out["cand_feats32"][chosen_k]
            target_eng.notify_chosen_action(0, cf_true)

            # Counterfactual wrong-action check on the exact same latent `(slots_t, rssm_h_t)`:
            st0 = target_eng._agent_states[0]
            sl_np, ps_np, sc_np, h_np, _ = st0["_last_vis_step"]
            wrong_k = CAND_IDX_EVADE_REFUGE if chosen_k == 0 else 0
            cf_wrong = -out["cand_feats32"][wrong_k].copy()
            with torch.no_grad():
                pred_true_t, _ = target_eng.models["slot_cortex"].predict_next_visual_field(
                    target_eng._t(sl_np[None, ...], torch.float32),
                    target_eng._t(ps_np[None, ...], torch.float32),
                    target_eng._t(sc_np[None, ...], torch.float32),
                    target_eng._t(cf_true[None, :], torch.float32),
                    rssm_h=target_eng._t(h_np[None, :], torch.float32),
                )
                pred_wrong_t, _ = target_eng.models["slot_cortex"].predict_next_visual_field(
                    target_eng._t(sl_np[None, ...], torch.float32),
                    target_eng._t(ps_np[None, ...], torch.float32),
                    target_eng._t(sc_np[None, ...], torch.float32),
                    target_eng._t(cf_wrong[None, :], torch.float32),
                    rssm_h=target_eng._t(h_np[None, :], torch.float32),
                )
            p_true_np = pred_true_t[0].cpu().numpy()
            p_wrong_np = pred_wrong_t[0].cpu().numpy()
            actual_nxt_vis8 = np.concatenate([nxt["fovea_patch"], nxt["ventral_patch"]], axis=-1)

            if (not nxt["respawn_flag"]) and (not nxt.get("shock_event", False)) and t_idx >= 2:
                vis_maes.append(float(np.mean(np.abs(actual_nxt_vis8 - p_true_np))))
                depth_maes_m.append(
                    float(np.mean(np.abs(actual_nxt_vis8[:, :, 0] - np.clip(p_true_np[:, :, 0], 0.0, 1.0)))) * float(cfg.fovea_max_range_m)
                )
                wrong_act_maes.append(float(np.mean(np.abs(p_true_np - p_wrong_np))))
            cf_spreads.append(float(out["wm_cf_spread"]))

            comb_surp = float(out["world_surprise"]) + float(out["vis_pred_surprise"])
            if cur.get("shock_event", False):
                event_surp.append(comb_surp)
            elif 8 <= t_idx <= 25 and (not cur["respawn_flag"]):
                calm_surp.append(comb_surp)

            last_ubwm_bytes = pack_ubwm_world_model(
                episode_id=cur["episode_id"],
                physics_tick=cur["physics_tick"],
                chosen_cand_idx=chosen_k,
                has_prev_pred=bool(out["wm_has_prev_pred"]),
                veto_mask_u8=int(out["wm_veto_mask_u8"]),
                vis_pred_mae=float(out["wm_vis_mae"]),
                depth_pred_mae_m=float(out["wm_depth_mae_m"]),
                world_kl_surprise=float(out["world_surprise"]),
                action_cf_spread=float(out["wm_cf_spread"]),
                pred_rew=out["pred_rew"],
                pred_surv=out["survival_probs"],
                pred_adv=out["pred_adv_probs"],
                pred_depth_u8=out["wm_pred_depth_u8"],
                pred_surf_u8=out["wm_pred_surf_u8"],
                pred_err_u8=out["wm_pred_err_u8"],
            )

        return {
            "vis_mae": float(np.mean(vis_maes)) if vis_maes else 0.0,
            "depth_mae_m": float(np.mean(depth_maes_m)) if depth_maes_m else 0.0,
            "action_cf_vis_delta": float(np.mean(wrong_act_maes)) if wrong_act_maes else 0.0,
            "rssm_3step_cf_spread": float(np.mean(cf_spreads)) if cf_spreads else 0.0,
            "calm_surprise": float(np.mean(calm_surp)) if calm_surp else 0.0,
            "discontinuity_surprise": float(np.mean(event_surp)) if event_surp else 0.0,
            "ubwm_bytes": last_ubwm_bytes,
        }

    rand_metrics = _eval_engine_on_traj(rand_eng, eval_traj)

    # If no pre-trained checkpoint was supplied, run short self-supervised + RL consolidation on `eval_traj` in RAM
    trained_from_scratch = False
    if not (load_weights_path and os.path.isfile(load_weights_path)):
        trained_from_scratch = True
        eng._agent_states.clear()
        for t_idx in range(len(eval_traj) - 1):
            cur = eval_traj[t_idx]
            nxt = eval_traj[t_idx + 1]
            req = {
                "slot_id": 0,
                "episode_id": cur["episode_id"],
                "fovea_patch": cur["fovea_patch"],
                "ventral_patch": cur["ventral_patch"],
                "proprio": cur["proprio"],
                "mem_compass": cur["mem_compass"],
                "mec_grid_code": cur["mec_grid_code"],
                "hd_ring_code": cur["hd_ring_code"],
                "believed_self_pos": cur["believed_self_pos"],
                "cand_poses": cur["cand_poses"],
                "cand_verbs": cur["cand_verbs"],
                "enable_learning": True,
            }
            out = eng.infer_conscious_gwt_batch([req])[0]
            ck = int(t_idx % 5)
            eng.notify_chosen_action(0, out["cand_feats32"][ck])
            eng.record_transition_and_maybe_train({
                "slot_id": 0,
                "episode_id": cur["episode_id"],
                "reward": float(nxt["step_reward"]),
                "hazard": float(cur["hazard"]),
                "next_hazard": float(nxt["hazard"]),
                "obj_adv_delta": 0.01 if float(nxt["step_reward"]) > 0.01 else 0.0,
                "done": False,
                "respawn": bool(nxt["respawn_flag"]),
                "enable_learning": True,
                "fovea_patch": cur["fovea_patch"],
                "ventral_patch": cur["ventral_patch"],
                "proprio": cur["proprio"],
                "mem_compass": cur["mem_compass"],
                "mec_grid_code": cur["mec_grid_code"],
                "hd_ring_code": cur["hd_ring_code"],
                "gwt_workspace": out["gwt_workspace"],
                "rssm_h": out["rssm_h"],
                "cand_feats32": out["cand_feats32"],
                "chosen_cand_feat32": out["cand_feats32"][ck],
                "chosen_idx": ck,
                "chosen_verb": int(cur["cand_verbs"][ck]),
                "proto_sym_id": int(out["proto_sym_id"]),
                "proto_embed": out["proto_embed"],
                "world_surprise": float(out["world_surprise"]),
                "self_surprise": float(out["self_surprise"]),
                "next_state": {
                    "fovea_patch": nxt["fovea_patch"],
                    "ventral_patch": nxt["ventral_patch"],
                    "proprio": nxt["proprio"],
                    "mem_compass": nxt["mem_compass"],
                    "mec_grid_code": nxt["mec_grid_code"],
                    "hd_ring_code": nxt["hd_ring_code"],
                    "cand_feats32": _extract_candidate_compass_features_np(
                        nxt["cand_poses"], nxt["cand_verbs"], nxt["proprio"], nxt["mem_compass"]
                    ),
                },
            })
        for _ in range(24):
            eng._train_minibatch(batch_size=16)
        for _ in range(2):
            eng.run_sleep_consolidation(epochs=6)

    wm_metrics = _eval_engine_on_traj(eng, eval_traj)
    ubwm_raw = wm_metrics.pop("ubwm_bytes")
    rand_metrics.pop("ubwm_bytes", None)
    unpacked_wm = unpack_ubwm_world_model(ubwm_raw) if ubwm_raw is not None else None
    spike_ratio = wm_metrics["discontinuity_surprise"] / max(1e-5, wm_metrics["calm_surprise"])

    out_queue.put({
        "ok": bool(
            unpacked_wm is not None
            and len(ubwm_raw or b"") == UBWM_TOTAL_BYTES
            and wm_metrics["vis_mae"] <= rand_metrics["vis_mae"] + 0.02
            and wm_metrics["action_cf_vis_delta"] > 1e-5
            and wm_metrics["rssm_3step_cf_spread"] > 1e-4
            and spike_ratio > 1.05
        ),
        "weights_source": load_weights_path if (load_weights_path and os.path.isfile(load_weights_path)) else "ephemeral_online_sleep_probe",
        "trained_from_scratch_in_ram": trained_from_scratch,
        "ubwm_packet_bytes": len(ubwm_raw or b""),
        "ubwm_crc_verified": unpacked_wm is not None,
        "trained_vis_pred_mae": round(wm_metrics["vis_mae"], 5),
        "untrained_random_vis_pred_mae": round(rand_metrics["vis_mae"], 5),
        "trained_depth_pred_mae_m": round(wm_metrics["depth_mae_m"], 4),
        "untrained_depth_pred_mae_m": round(rand_metrics["depth_mae_m"], 4),
        "counterfactual_action_vis_delta": round(wm_metrics["action_cf_vis_delta"], 5),
        "rssm_3step_candidate_spread": round(wm_metrics["rssm_3step_cf_spread"], 5),
        "calm_surprise_mean": round(wm_metrics["calm_surprise"], 5),
        "respawn_discontinuity_surprise": round(wm_metrics["discontinuity_surprise"], 5),
        "surprise_spike_ratio": round(float(spike_ratio), 3),
    })


def run_world_model_verification(load_weights_path: str = "", seed: int = 2026) -> Dict[str, Any]:
    """Run quantitative + counterfactual World Model verification inside a spawned GPU worker (`Barrier 1` safe)."""
    if "torch" in sys.modules:
        raise RuntimeError("Barrier 1 violation in parent before world-model verification!")
    with tempfile.TemporaryDirectory(prefix="ub3d_wm_verify_") as tmp_d:
        ctx = mp.get_context("spawn")
        q_out = ctx.Queue()
        p = ctx.Process(target=_gpu_isolated_world_model_probe_worker, args=(load_weights_path, int(seed), tmp_d, q_out))
        p.start()
        report = q_out.get(timeout=45.0)
        p.join(timeout=5.0)
    report["barrier1_parent_zero_torch"] = ("torch" not in sys.modules)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def build_cli_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Universal Brain 3D v2.4.0 — Domain-Agnostic 3D Cognitive Engine")
    ap.add_argument("--mode", type=str, default="verify_all", choices=["verify_all", "verify_world_model", "play", "train"])
    ap.add_argument("--env", type=str, default="builtin_3d", choices=["builtin_3d", "unity_tcp"])
    ap.add_argument("--task-profile", type=str, default="turf_objective", choices=list(get_task_profile("universal_tactical") and ["universal_tactical", "turf_objective"]))
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=38055)
    ap.add_argument("--ux-port", type=int, default=0)
    ap.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until interrupted or max-episodes)")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--policy-mode", type=str, default="pure_neural", choices=["scaffold", "anneal", "dagger", "pure_neural"])
    ap.add_argument("--anneal-transitions", type=int, default=1600)
    ap.add_argument("--scaffold-prior-scale", type=float, default=1.0, help="Scale [0..1] for hand-crafted L2 compass priors (0.0 = 100% autonomous neural)")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--timing-mode", type=int, default=TIMING_MODE_BG_ADAPTIVE, choices=[0, 1, 2, 3])
    ap.add_argument("--spatial-mode", type=int, default=SPATIAL_MODE_FULL_MEC_3D, choices=[0, 1, 2, 3])
    ap.add_argument("--stage-id", type=int, default=1, help="Default stage topology ID (>0 enables stage-keyed schema bank)")
    ap.add_argument("--hippo-memory-mode", type=str, default=HIPPO_MEM_ADAPTIVE, choices=list(HIPPO_MEM_MODES))
    ap.add_argument("--visual-mode", type=str, default=VISUAL_MODE_RAYCAST, choices=[VISUAL_MODE_RAYCAST, VISUAL_MODE_NEURAL_STEREO, VISUAL_MODE_CALIBRATE])
    ap.add_argument("--load-weights", type=str, default="")
    ap.add_argument("--save-weights", type=str, default="")
    ap.add_argument("--depth-weights", type=str, default="")
    ap.add_argument("--save-depth-weights", type=str, default="")
    ap.add_argument("--metrics-out", type=str, default="")
    ap.add_argument("--enable-learning", action="store_true", default=False)
    ap.add_argument("--disable-learning", action="store_true", default=False)
    ap.add_argument("--autosave-per-episode", action="store_true", default=False)
    ap.add_argument("--sleep-epochs", type=int, default=6)
    ap.add_argument("--allow-broca-motor-bias", action="store_true", default=False)
    ap.add_argument("--llm-backend", type=str, default="auto", choices=["symbolic", "ollama", "auto", "none"])
    ap.add_argument("--ollama-model", type=str, default="gemma4:12b")
    ap.add_argument("--ollama-url", type=str, default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-mode", type=str, default="hybrid", choices=["hybrid", "cpu", "gpu"])
    ap.add_argument("--disable-strategy-kb", action="store_true", default=False)
    ap.add_argument("--strategy-db-path", type=str, default="")
    ap.add_argument("--disable-safety-shield", action="store_true", default=False, help="Disable heuristic SafetyShield overrides for pure neural ablation")
    ap.add_argument("--disable-strict-pomdp", action="store_true", default=False, help="Allow ground-truth proprio[0:3] instead of EKF-SLAM believed_self_pos")
    ap.add_argument("--export-field-maps-shm", action="store_true", default=False, help="Publish 11.5KB 4-layer field map arrays to optional SHM bus")
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--watch-stdin", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=2026)
    return ap


def main() -> int:
    mp.freeze_support()
    args = build_cli_arg_parser().parse_args()
    if args.mode == "verify_all":
        ok = run_full_self_verification()
        return 0 if ok else 1
    if args.mode == "verify_world_model":
        rep = run_world_model_verification(load_weights_path=args.load_weights, seed=args.seed)
        return 0 if rep.get("ok") else 1

    learn_flag = True if args.mode == "train" else False
    if args.enable_learning:
        learn_flag = True
    if args.disable_learning:
        learn_flag = False

    cfg = Brain3DConfig(
        task_profile=args.task_profile,
        timing_mode=args.timing_mode,
        spatial_mode=args.spatial_mode,
        default_stage_id=args.stage_id,
        hippo_memory_mode=args.hippo_memory_mode,
        visual_mode=args.visual_mode,
        policy_mode=args.policy_mode,
        anneal_transitions=args.anneal_transitions,
        scaffold_prior_scale=(0.0 if (args.policy_mode == "pure_neural" and not learn_flag) else float(np.clip(args.scaffold_prior_scale, 0.0, 1.0))),
        time_scale=args.time_scale,
        enable_learning=learn_flag,
        autosave_per_episode=args.autosave_per_episode,
        sleep_epochs_per_episode=max(0, int(args.sleep_epochs)),
        allow_broca_motor_bias=args.allow_broca_motor_bias,
        load_weights_path=args.load_weights,
        save_weights_path=args.save_weights,
        depth_weights_path=args.depth_weights,
        save_depth_weights_path=args.save_depth_weights,
        metrics_out_path=args.metrics_out,
        llm_backend=args.llm_backend,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        ollama_compute_mode=args.ollama_mode,
        enable_strategy_kb=(not bool(args.disable_strategy_kb)),
        strategy_db_path=args.strategy_db_path,
        enable_safety_shield=(not bool(args.disable_safety_shield)),
        strict_pomdp_observation=(not bool(args.disable_strict_pomdp)),
        export_field_maps_to_shm=bool(args.export_field_maps_shm),
        unity_host=args.host,
        unity_port=args.port,
        ux_telemetry_port=args.ux_port,
        seed=args.seed,
    )
    dur = float(args.duration)
    if dur <= 0.0 and args.env == "builtin_3d" and args.max_episodes <= 0:
        dur = 15.0
    summary = run_universal_brain_3d_orchestrator(
        cfg,
        env_backend=args.env,
        duration_sec=dur,
        max_episodes=args.max_episodes,
        parent_pid=args.parent_pid,
        watch_stdin=args.watch_stdin,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
