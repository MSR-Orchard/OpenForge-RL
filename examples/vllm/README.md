```bash
uv pip install vllm==0.15.1
uv pip install 'fastapi<0.137'
```

If the vLLM server must be reachable across a private-cluster boundary (your
GPU host cannot expose ports), relay it through a public machine using the
port-forwarding recipes in `examples/verl/README.md` (substitute the vLLM port
for 12691).
