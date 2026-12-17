# MiniCPM-o 5.0 realtime duplex on NVIDIA H100

## Summary

OpenBMB MiniCPM-o 5.0 uses a streaming Thinker for turn decisions and text.
Start with the two-device profile to check input processing. Add the Talker
and causal vocoder for speech. This community recipe targets online serving
from a local checkpoint. Maintenance follows the MiniCPM-o model code.

## Supported model contract

| Task | Input | Output |
| --- | --- | --- |
| Realtime duplex | Mono 16 kHz PCM16 audio in one-second units, optionally paired with a video frame | Listen or Speak decisions and text |
| Realtime duplex with speech | Same input plus a reference WAV for the assistant voice | Text and mono 24 kHz PCM16 speech |

| Profile | H100 placement | Settings |
| --- | --- | --- |
| [Thinker](../../vllm_omni/deploy/minicpmo_5_0.yaml) | GPUs 0 and 1 | BF16, TP2, up to eight sessions |
| [Speech](../../vllm_omni/deploy/minicpmo_5_0_audio.yaml) | Thinker on GPUs 0 and 1, Talker and vocoder on GPU 2 | BF16 Thinker, TP2, up to eight sessions |

## References

- [OpenBMB model family](https://github.com/OpenBMB/MiniCPM-o)
- [Supported models](../../docs/models/supported_models.md)
- [Duplex API and session options](../../docs/serving/realtime_duplex_api.md#minicpm-o-50)
- [Shared interruption client](../../examples/online_serving/barge_in_client.py)

## Checkpoint and software

Set `MODEL_PATH` to a trusted local MiniCPM-o checkpoint. The configuration
must specify version `5.0`, text model type `qwen3_5_moe_text` and 16x vision
downsampling. The tokenizer and processor must support duplex sessions.

| Component | Requirement |
| --- | --- |
| vLLM | A build providing `MiniCPMO5_0` in `vllm.model_executor.models.minicpmo5` |
| vLLM-Omni | A checkout containing both profiles above, with the CUDA runtime installed |
| Speech only | Causal StepAudio2 from `minicpmo-utils`, a working WAV decoder and `assets/token2wav_causal_vocoder` under the checkpoint |

Run this import check in the serving environment before allocating devices.

```bash
python -c "from vllm.model_executor.models.minicpmo5 import MiniCPMO5_0"
```

## Hardware and qualification

The profiles target two or three NVIDIA H100 GPUs on one host.
Both are configuration-only for this revision. The checks cover profile
merging and class loading. No minimum HBM capacity, interconnect, driver,
host RAM, latency or throughput has been qualified for this revision.

## Command

Run from the repository root. Use one profile at a time.

```bash
vllm serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --deploy-config vllm_omni/deploy/minicpmo_5_0.yaml
```

For speech, verify the additional dependency and select the three-stage profile.

```bash
python -c "from stepaudio2 import Token2wav"
vllm serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --deploy-config vllm_omni/deploy/minicpmo_5_0_audio.yaml
```

## Verification

Check readiness with `curl -fsS http://127.0.0.1:8099/health`. For text,
[open a duplex session](../../docs/serving/realtime_duplex_api.md#open-a-session)
using the served model name and `create_duplex_session_config(modalities=("text",))`.
Send a spoken question and inspect the response text when the model speaks.

For speech, run the shared client in a second terminal with the same
`MODEL_PATH`. Provide two mono 16 kHz PCM16 input files and a reference voice.
The MiniCPM-o 4.5 preset configures the shared audio transport.

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime --model "$MODEL_PATH" \
    --preset minicpmo_4_5 --ref-audio reference.wav \
    --question-wav question.wav --interrupt-wav follow_up.wav \
    --output-dir ./duplex_out
```

Check that spoken responses produce playable 24 kHz WAV files and that the
session closes. A Listen decision alone produces no waveform.

## Supported features

| Feature | Status |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Both profiles use the realtime WebSocket endpoint |
| [Canvas positions and turn policy](../../docs/design/fullduplex.md#minicpm-o-50-duplex) | Unsliced frames, fixed slot protocol per session, sliding window off |
| Speech synthesis | Three-stage profile only, with a 4,096-position Talker budget per turn |
| Offline inference, HTTP chat completions and action capture | Outside these profiles |
