---
id: product/scope
spec: The first release publishes the theory and the forward performance (prefill and decode); the backward and training results come in later versions.
applies-to:
  - "README.md"
  - "fsla/routing/decay.py"
---
## What

The first release's claims are the construction's justification and theory and the forward kernels' performance (prefill and
decode) at design scale, an end to end forward implementation that stands as a valid artifact on its own. It states no backward,
training or quality result; the backward and training results come in later versions. The decay is in the interface and refused
at run time ([decay](../interface/decay.md)).

## Why

Blake (2026-08-17): "v1 publishes justification, theory, and decode/prefill/backward PERFORMANCE results only -- no training
results".

Blake (2026-12-15), on the scope: "a real and fast end to end forward implementation ... alongside our justification, without any
backwards or training runs ... we can amend the paper later with backwards and training later"; "i fully intend to come back in v2
on arxiv and add training later anyway, but obviously v1 should be a valid artifact on its own".
