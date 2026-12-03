# Third-party notices

The built-in model option (`python -m voice_agent.builtin fetch`) downloads the pieces below from their original publishers when you run it. None of them is committed to or redistributed by this repository: `src/voice_agent/builtin/manifest.json` lists each file with the size and SHA-256 it must have, and a file that does not match is never used.

## llama.cpp

- What: the `llama-server` program and its libraries, release `b12760` (commit `d9dae03443bd8cae19b2ecd75d5da316b0b238e7`).
- Author: the ggml-org / llama.cpp contributors.
- License: MIT. [LICENSE](https://github.com/ggml-org/llama.cpp/blob/d9dae03443bd8cae19b2ecd75d5da316b0b238e7/LICENSE).
- Source of the download: [release b12760](https://github.com/ggml-org/llama.cpp/releases/tag/b12760).

The Windows release zips also contain `libomp.dll`, the LLVM OpenMP runtime, under the Apache License 2.0 with LLVM Exceptions. Its license text, `LICENSE-LLVM-OpenMP`, is unpacked beside it.

## NVIDIA CUDA runtime

- What: `cudart`, `cublas` and `cublasLt` DLLs, shipped in llama.cpp's `cudart-llama-bin-win-cuda-13.5-x64.zip` and used by the CUDA build.
- License: NVIDIA's CUDA Toolkit license agreement, [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html).
- These libraries are downloaded from the llama.cpp release above and are never redistributed by this repository.

## Qwen3.5-4B

- What: the model weights, quantized to Q4_K_M (`Qwen3.5-4B-Q4_K_M.gguf`).
- Author: Alibaba Qwen. GGUF conversion by Unsloth.
- License: Apache-2.0. [LICENSE](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE).
- Source of the download: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523).

## gpt-oss-20b

- What: the model weights in MXFP4 (`gpt-oss-20b-MXFP4.gguf`).
- Author: OpenAI. GGUF conversion by ggml-org.
- License: Apache-2.0. [LICENSE](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/LICENSE).
- Use is also subject to OpenAI's [gpt-oss usage policy](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/USAGE_POLICY).
- Source of the download: [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8).
