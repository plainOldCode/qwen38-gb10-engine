# Third-party notices

This repository contains original Apache-2.0 operator and test code. The
serving image and any source mounted into it remain subject to their own
licenses and notices.

* **SGLang** is Apache-2.0. The pinned downstream image is
  `lmsysorg/sglang:nightly-dev-cu13-20260817-d91c3682`, commit
  `d91c3682b0b429e4c70df63cd57f819588ce29b0`.
* **Qwen3.8 Flash overlay** is consumed from the vendor image and is not
  relicensed by this repository. Its recorded overlay is
  `Qiaolin-Yu/sglang-qwen-next#38` (`3ea3a37a1`, `12070370f`).
* **Mia AI Lab / DeepSeek material** is used only as documented design
  provenance. No model-specific kernel code is copied into this repository.
* **NVIDIA CUDA, NCCL, Triton, FlashInfer, PyTorch, and ModelOpt** retain the
  licenses shipped with their respective images and packages.

Before publishing a derived image, `q38-engine audit` records the exact image
digest, source diff, package inventory, and any additional notices supplied by
the image owner.
