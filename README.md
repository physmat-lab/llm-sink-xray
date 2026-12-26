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

- **Empirical Lab Portal & 4K Benchmarks**: https://physmatlab.com/
- **Commercial Licensing & Custom GPU / Optics / AI Optimization**: `licensing@physmatlab.com`

## License

MIT — PhysMat Lab (`hello@physmatlab.com`)
---

## Hosted Zero-Login MCP, Base Mainnet x402 & PhysMat Lab Commercial Suite

- **Remote MCP Gateway (Zero Login Free Tier)**: `https://api.physmatlab.com/mcp` — [Live Sandbox & Setup](https://physmatlab.com/mcp.html?utm_source=github&utm_medium=readme&utm_campaign=llm-sink-xray)
- **Official Base Mainnet x402 Signal Mesh**: [`https://api.physmatlab.com/.well-known/x402.json`](https://api.physmatlab.com/.well-known/x402.json) (PayAI gasless EIP-3009 USDC, `.05–.25/call` + 5 free live samples)
- **Commercial Licensing & Custom Pipelines**: [Pricing ($19–,500)](https://physmatlab.com/pricing.html?utm_source=github&utm_medium=readme&utm_campaign=llm-sink-xray) · [Enterprise NDA & 4-Modality Data](https://physmatlab.com/enterprise.html?utm_source=github&utm_medium=readme&utm_campaign=llm-sink-xray)