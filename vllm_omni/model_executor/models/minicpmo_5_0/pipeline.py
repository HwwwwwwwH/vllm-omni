# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import replace

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE


def _is_o5(config: object) -> bool:
    return str(getattr(config, "version", "")) == "5.0" and getattr(config, "text_model_type", "") == "qwen3_5_moe_text"


MINICPMO_5_0_PIPELINE = PipelineConfig(
    model_type="minicpmo_5_0",
    model_arch="MiniCPMO50OmniForConditionalGeneration",
    hf_architectures=("MiniCPMO", "MiniCPMO5_0", "MiniCPMO50OmniForConditionalGeneration"),
    hf_config_predicate=_is_o5,
    default_deploy_config_name="minicpmo_5_0.yaml",
    duplex_plugin="vllm_omni.model_executor.models.minicpmo_5_0.duplex.plugin.MiniCPMO50DuplexPlugin",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="llm",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="latent",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": True,
                "ignore_eos": True,
                "stop_token_ids": [248102, 248114, 248116],
            },
        ),
    ),
)


MINICPMO_5_0_AUDIO_PIPELINE = replace(
    MINICPMO_5_0_PIPELINE,
    model_type="minicpmo_5_0_audio",
    hf_architectures=(),
    default_deploy_config_name="minicpmo_5_0_audio.yaml",
    stages=(
        MINICPMO_5_0_PIPELINE.stages[0],
        replace(
            MINICPMO_4_5_PIPELINE.stages[1],
            model_arch=MINICPMO_4_5_PIPELINE.model_arch,
            custom_process_input_func="vllm_omni.model_executor.stage_input_processors.minicpmo_5_0.llm2tts",
            async_chunk_process_next_stage_input_func=(
                "vllm_omni.model_executor.stage_input_processors.minicpmo_5_0.tts2code2wav"
            ),
        ),
        replace(MINICPMO_4_5_PIPELINE.stages[2], model_arch="MiniCPMO50Code2Wav"),
    ),
)
