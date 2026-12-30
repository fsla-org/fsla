---
id: documentation/method-and-backend
rule: Describe FSLA as an attention mechanism, attribute API capabilities to the library and scope hardware and precision requirements to the relevant backend.
applies-to:
  - "README.md"
  - "docs/guides/**"
  - "pyproject.toml"
  - "fsla/__init__.py"
  - "CITATION.cff"
enforced-by: review: deciding which restrictions follow from the mathematics requires reading the claim in context
---
Open the README and release notes with the method and what users can do with the library.
Keep the inference limitation visible. Put device, precision and platform details in installation
or compatibility guidance. When describing performance, name the tested configuration.

## Good

FSLA uses factored addresses to access a recurrent state. The PyTorch library supports
stateful inference. The CUDA backend takes BF16 hidden states.

## Bad

FSLA requires an NVIDIA B200 and BF16 hidden states.
