# llm-sink-xray

Lightweight mechanistic interpretability probe that exposes the **Attention Sink Dual-Tower** inside open-source Transformers:

1. **Early-layer spike (e.g., L3)** — a single FFN neuron injects a massive norm beacon at Token `#0` so idle attention heads can dump unused Softmax probability mass.
2. **Late-layer cancellation (e.g., L31)** — an equal-and-opposite pulse cancels the beacon before the unembedding head, causing `||FFN|| / ||Residual||` to jump `~10x–20x` while L3 sits at `~1.0x`.
3. **Token `#1` cliff drop** — just one left neighbor shuts off the SwiGLU gate completely via RoPE phase shift.

## Quick Start

```bash
pip install -e .

# Instant 1-second empirical reference X-Ray chart (no weight download)
llm-sink-xray --demo --out results/

# Run live hooks on any open-source HuggingFace CausalLM
llm-sink-xray --model Qwen/Qwen2.5-3B --prompt "The capital of France is" --out results/
```

## Live Showcase & Licensing

- **Empirical Lab Portal & 4K Benchmarks**: https://physmat-lab.github.io/
- **Commercial Licensing & Custom GPU / Optics / AI Optimization**: `fanmo2004@outlook.com`

## License

MIT — MoFan · PhysMat Lab (`fanmo2004@outlook.com`)
