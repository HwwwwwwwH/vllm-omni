# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Forward each completed Talker unit to the causal vocoder."""

from functools import partial

from .minicpmo_4_5_omni import llm2tts as _llm2tts
from .minicpmo_4_5_omni import tts2code2wav_async_chunk

llm2tts = partial(_llm2tts, unit_aligned=True)
tts2code2wav = partial(tts2code2wav_async_chunk, unit_aligned=True)
