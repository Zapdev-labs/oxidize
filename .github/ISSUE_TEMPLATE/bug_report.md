---
name: Bug report
about: Wrong output, a crash, or a build failure
title: ''
labels: ''
assignees: ''

---

**What happened**
What you saw, and what you expected instead.

**To reproduce**
The exact command line, and the model it was run on (Hugging Face repo and
file name, or the architecture and quantization type if it is private).

```
./oxidize-c --model ... --prompt ...
```

**Build**
- `./oxidize-c --version`:
- Build target (`make`, `make avx512`, `make cuda`, `make vulkan`):
- Compiler and version:

**System**
- OS and kernel:
- CPU:
- GPU and driver, if a GPU backend is involved:

**Output**
The error text, or the log from a run with `--verbose`.
