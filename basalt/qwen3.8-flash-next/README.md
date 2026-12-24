# Qwen3.8-Flash-Next · Basalt

This recipe serves the verified Basalt repack of the local Unsloth UD-IQ4_XS
weights with the same API model ID used by the Strata recipe. Basalt uses the
two RTX PRO 6000 GPUs in split mode, int8 KV, YaRN ×2, a 12 GiB resident RAM
budget, and MTP with verification width 8. The configured context is 524,288
tokens. See the [measured workloads](../../README.md#engine-benchmarks).

From the controller root:

```bash
./check.sh basalt/qwen3.8-flash-next
./start.sh basalt/qwen3.8-flash-next
./status.sh
./smoke-test.sh basalt/qwen3.8-flash-next
./stop.sh
```

Stop any running recipe before switching. The common controller owns
`127.0.0.1:8080`, the serving process, and the sleep inhibitor. To use
authentication, set `LOCAL_LLM_API_KEY` in the environment or this recipe's
private `.env`.

## Local prerequisites

- Install the pinned [Basalt v0.11.0 Linux x64 release](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)
  in this recipe's ignored `Basalt/` directory, with its own `.venv` as described
  in [the upstream install guide](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/install.md).
- Keep the verified `Qwen3.8-FN-UD-IQ4_XS.basalt` pack at the NVMe path in
  [`basalt.json`](basalt.json). The pack includes the MTP weights. The recipe
  checks the executable hash, pack size and pack header without rereading the
  full pack. Check and start do not fetch or convert weights.
