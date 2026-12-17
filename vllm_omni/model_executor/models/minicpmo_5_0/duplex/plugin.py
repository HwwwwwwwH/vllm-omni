# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse the MiniCPM-o transport and reserve exactly one unsliced grid per frame."""

from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from math import sqrt

import pybase64
from PIL import Image
from pydantic import ValidationError

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError, reject_changed_runtime_value
from vllm_omni.model_executor.common.duplex.payload import payload_audio
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45DuplexPlugin,
    _duplex_frames,
    _duplex_pcm_sample_count,
    build_duplex_data_plane_prompt,
    duplex_first_append_unit_count,
)

from .config import OPTIONS_KEY, DuplexOptions


def frame_grid(width: int, height: int) -> tuple[int, int]:
    """Patch grid after the 448px area resize and both 2x2 merges."""
    if min(width, height) <= 0:
        raise ValueError("Frame dimensions must be positive")
    ratio = width / height
    h = int(448 / sqrt(ratio))
    w = int(h * ratio)
    return max(1, round(h / 56)) * 4, max(1, round(w / 56)) * 4


def vision_slots(grid: tuple[int, int]) -> int:
    h, w = grid
    return (h // 4) * (w // 4) + 2


def _grid_from_frame(frame: str) -> tuple[int, int]:
    with Image.open(BytesIO(pybase64.b64decode(frame, validate=True))) as image:
        return frame_grid(*image.size)


def _parse_options(config: DuplexSessionConfig, defaults: Mapping[str, object]) -> DuplexOptions:
    if config.extra_body.get("sliding_window_mode", "off") != "off":
        raise DuplexRuntimeConfigError(
            "MiniCPM-o 5.0 hybrid attention requires sliding_window_mode=off",
            code="unsupported_sliding_window",
        )
    values = dict(defaults)
    if config.temperature is not None:
        values["temperature"] = config.temperature
    if config.max_tokens is not None:
        values["max_new_speak_tokens_per_chunk"] = config.max_tokens
    values.update({k: v for k, v in config.extra_body.items() if k in DuplexOptions.model_fields})
    for key, value in (("top_k", config.top_k), ("top_p", config.top_p)):
        if value is not None:
            values[key] = value
        elif key not in config.extra_body:
            values.pop(key, None)
    try:
        return DuplexOptions.model_validate(values)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        raise DuplexRuntimeConfigError(f"{error['loc'][0]}: {error['msg']}") from exc


def _apply_options(runtime: dict, opts: DuplexOptions) -> dict:
    runtime[OPTIONS_KEY] = opts.model_dump()
    runtime["duplex_window_config"]["sliding_window_mode"] = "off"
    runtime.setdefault("duplex_stage_max_tokens", {})["0"] = opts.max_new_speak_tokens_per_chunk
    sampling = runtime.setdefault("duplex_stage_sampling_params", {}).setdefault("0", {})
    sampling.update(opts.model_dump(include={"temperature", "top_k", "top_p", "repetition_penalty"}))
    return runtime


class MiniCPMO50DuplexPlugin(MiniCPMO45DuplexPlugin):
    plugin_id = "minicpmo50"
    private_runtime_config_keys = MiniCPMO45DuplexPlugin.private_runtime_config_keys | {OPTIONS_KEY}

    def capabilities(self, *, max_sessions: int):
        return replace(
            super().capabilities(max_sessions=max_sessions),
            optional_input_modalities=frozenset({"audio", "video"}),
            supports_action_capture=False,
            supports_chat_completions=False,
        )

    def action_capture_stage_ids(self) -> frozenset[int]:
        return frozenset()

    async def prepare_runtime_config(self, config, *, model_config=None):
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "downsample_mode", "16x") != "16x":
            raise ValueError("MiniCPM-o 5.0 duplex requires 16x downsampling")
        opts = _parse_options(config, {"slot_protocol": getattr(hf_config, "duplex_slot_protocol", True)})
        runtime = await super().prepare_runtime_config(config, model_config=model_config)
        return _apply_options(runtime, opts)

    def runtime_config_for_update(self, config, current):
        opts = _parse_options(config, current[OPTIONS_KEY])
        reject_changed_runtime_value(
            opts.slot_protocol,
            current[OPTIONS_KEY]["slot_protocol"],
            message="slot_protocol cannot change during a duplex session",
            code="slot_protocol_update_unsupported",
        )
        runtime = super().runtime_config_for_update(config, current)
        return _apply_options(runtime, opts)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        opts = runtime_config[OPTIONS_KEY]
        frames = _duplex_frames(payload)
        grids = [_grid_from_frame(frame) for frame in frames]
        if isinstance(payload, dict):
            payload = {**payload, "frame_grids": grids}
        delta = 0
        if opts["slot_protocol"]:
            first_audio = seq <= 1 or (isinstance(payload, dict) and payload.get("first_audio_window"))
            units = (
                (duplex_first_append_unit_count(payload) or 1)
                if first_audio
                else max(1, (_duplex_pcm_sample_count(payload) or 0) // 16000)
            )
            delta += units + int(seq > 1)
            if frames:
                delta += 2
            if payload_audio(payload) is not None:
                delta += 2 * units
        prompt = build_duplex_data_plane_prompt(
            request_id=request_id,
            fence=fence,
            session_config=session_config,
            runtime_config=runtime_config,
            seq=seq,
            turn_seq=turn_seq,
            payload=payload,
            final=final,
            vision_tokens=sum(map(vision_slots, grids)),
            extra_tokens=delta,
            force_listen=seq <= opts["force_listen_count"],
        )
        return DuplexAppendPlan(prompt=prompt)
