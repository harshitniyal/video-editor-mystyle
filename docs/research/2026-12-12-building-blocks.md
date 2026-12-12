# Building-block research (2026-12-12)

Source: an Antigravity research run. Repo names, licenses and star counts come from that run and have not been checked by hand.

| Need | Pick | Alternatives / notes |
|---|---|---|
| Cut detection | PySceneDetect (BSD-3) | TransNetV2 (MIT, GPU via PyTorch; stronger on very fast cuts) |
| Zoom / punch-in | OpenCV affine estimation (`estimateAffinePartial2D`) | No ready library. Kornia if GPU batching is needed |
| Beat tracking | librosa (ISC) | beat_this (better quality, but the checkpoint license is non-commercial). Avoid madmom on Windows |
| Transcription | faster-whisper (MIT) | whisper-timestamped is AGPL |
| Diarization, no HF token | sherpa-onnx (Apache-2.0) | WhisperX/pyannote need a HuggingFace token |
| Premiere sequence | OpenTimelineIO + otio-fcp-adapter | The adapter does **not** write Basic Motion scale keyframes. Post-process the xmeml `<filter>` blocks, or add zooms via ExtendScript |

## Effect on the plans

- Plan B: use sherpa-onnx for single-mic street interviews. This resolves the spec's HF-token open question.
- Plan C: build cuts with OTIO, then add scale keyframes ourselves.

## Still to do

The search for existing reference-to-edit repos (full pipelines, LLM editors, Premiere/Resolve MCP servers) failed twice on Antigravity. Rerun it on the new device.
