# Local LLM

Run one local model at **127.0.0.1:8080**. Switch models explicitly with scripts.

This repository contains controller and recipe source. Engine checkouts, model
weights, Python environments and installed server configs are local prerequisites,
not bundled downloads. On a new host, prepare the pinned upstream engines and
models, then supply the installed config/interpreter paths selected by each
`recipe.json`. The Maya preparation adapter requires that installed config;
it is not a fresh-machine bootstrapper.

```bash
./list.sh
./check.sh maya/glm-5.3-flash
./start.sh maya/glm-5.3-flash
./status.sh
./smoke-test.sh
./stop.sh

# Start another model after stopping:
./start.sh basalt/qwen3.8-flash-next
```

## Recipes

| Recipe | API model | Context capacity |
| --- | --- | --- |
| [maya/glm-5.3-flash](maya/glm-5.3-flash/) | `glm-5.3-flash` | 524288 |
| [maya/deepseek-v4.1-flash](maya/deepseek-v4.1-flash/) | `deepseek-v4.1-flash-1017` | 524288 |
| [strata/qwen3.8-flash-next](strata/qwen3.8-flash-next/) | `qwen3.8-flash-next-unsloth-ud-iq4_xs` | 524288 |
| [basalt/qwen3.8-flash-next](basalt/qwen3.8-flash-next/) | `qwen3.8-flash-next-unsloth-ud-iq4_xs` | 524288 |

Use `http://127.0.0.1:8080/v1` in OpenAI-compatible clients. Select the model
matching `status.sh`; the endpoint does not route requests between models.
Context capacity is not proof of full-window input quality or memory usage.

## Engine benchmarks

[Basalt v0.11.0](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6)
was tested against Strata (`fb58e0d`) and Maya v1.1.55 using the same local
quantized weights. Tests ran one engine at a time on two RTX PRO 6000 Blackwell
GPUs with a 300 W power limit per card. Each row averages two single-stream
requests with the same fresh prompt per model, temperature 0, and 256 generated
tokens. MTP is multi-token prediction.

| Model | Engine | Drafting | Input tokens | First token | Decode | Full reply |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next UD-IQ4_XS | Strata | Off | 50,043 | 5.25 s | 132.5 tok/s | 7.18 s |
| Qwen3.8-Flash-Next UD-IQ4_XS | Basalt | Off | 50,043 | **3.57 s** | **180.2 tok/s** | **4.99 s** |
| Qwen3.8-Flash-Next UD-IQ4_XS | Strata | MTP | 50,043 | 5.93 s | 193.2 tok/s | 7.25 s |
| Qwen3.8-Flash-Next UD-IQ4_XS | Basalt | MTP | 50,043 | **3.99 s** | **308.8 tok/s** | **4.81 s** |
| GLM-5.3-Flash Maya-L IQ3_S | Maya | MTP | 41,822 | **24.01 s** | **124.9 tok/s** | **26.05 s** |
| GLM-5.3-Flash Maya-L IQ3_S | Basalt | Off | 41,821 | 25.14 s | 54.5 tok/s | 29.82 s |
| GLM-5.3-Flash Maya-L IQ3_S | Basalt | MTP | 41,821 | 60.56 s | 67.3 tok/s | 64.35 s |

**Qwen:** Basalt finished sooner with and without drafting. The repack verified
all 1,224 source tensors. Both engines used int8 KV and YaRN ×2. The MTP runs
used the same drafter weights with verification widths of four on Strata and
eight on Basalt. Each engine passed one structured tool call and retrieved three
markers from a 272,491-token uncached prompt.

**GLM:** Maya finished sooner on both fresh prompts and the cached follow-up.
Basalt with drafting off streamed its first token sooner on the short prompt and
cached follow-up. The repack verified all 1,412 source tensors. Maya used FP16 KV
and a layer split; Basalt used FP32 caches and split experts across the two GPUs.
Basalt staged peer transfers through host memory in both model tests, and its
GLM drafter stored experts in system RAM.

**DeepSeek:** Basalt v0.11.0 has no [supported EXL3 pack path for DeepSeek](https://github.com/jesdga95/basalt/issues/2697#issuecomment-7778985426),
so the installed 1017 EXL3 weights have no matched comparison. These tests cover
the measured prompts and profiles; full 524,288-token inputs remain unqualified.

## OpenCode

Use one provider ID, `local-llm`, for all three models. Merge the
[provider fragment](deployment/opencode-provider.json) under `providers.local-llm`
in your global OpenCode config. With GLM running, select
`local-llm/glm-5.3-flash#fast` or `local-llm/glm-5.3-flash#thinking`.
The root default uses `"model": "local-llm/glm-5.3-flash"` (no variant suffix).

DeepSeek and Qwen use the same `local-llm/` prefix and their API model IDs above.
Both Qwen recipes use the same API model ID, so switching its engine does not
require a client config change.
Selecting a client model does not switch the server: stop/start the matching
recipe first. OpenCode reloads config changes automatically; `/reload` forces a
refresh. Keep authentication values in private environment/file references.

## Preparation

Maya recipes use the pinned upstream Maya installer, not a custom build/pack pipeline:

```bash
bash maya/glm-5.3-flash/install.sh               # preview
bash maya/glm-5.3-flash/install.sh --run         # execute; stop models first
```

Setup uses local weights, `--no-start`, text-only mode and no calibration or model
download request. It may install Python dependencies, compile and generate packs
and configs. Review its output before changing the serving config selected by
`recipe.json`; installer defaults need not match the selected profile.
The Qwen recipe pages document the local prerequisites for Strata and Basalt.

## Layout

```text
deployment/          shared lifecycle, preparation adapter and read-only asset checks
maya/<model>/        Maya recipes
strata/<model>/      Strata recipes
basalt/<model>/      Basalt recipes
tests/               CPU-only tests
state/               private process receipts and per-run configurations
logs/                private run logs
```

Each recipe owns its engine revision, interpreter, installed config and integrity
fingerprint. Model weights, packs and draft assets live on the NVMe. Check/start
do not download, build or modify them. Secrets belong in private environments,
not tracked files. Optional `LOCAL_LLM_API_KEY` enables API authentication.

Model folders under `/mnt/deepseek-nvme1/strata-data/models/`:

```text
DeepSeek-V4.1-Flash-1017/          DeepSeek EXL3 files (Maya default)
Maya-L/                          GLM GGUF files and adjacent pack/ (Maya default)
DeepSeek-V4.1-Flash-1017-Engram/   shared real Engram shards
unsloth-UD-IQ4_XS/                Qwen GGUF files (Strata default)
```

Model revisions identify the source in manifests, not directory names.
Qwen's MTP draft assets live directly in `/mnt/deepseek-nvme1/strata-data/mtp/`;
native and Docker configs use its `rt/` directory, without a Workspace data-folder dependency.

`start.sh` runs the server in the background and waits for readiness. A different
model, busy port, locked assets or insufficient VRAM causes refusal, not process
termination. Closed TCP connections do not delay a Linux restart; an active
listener still causes refusal. `stop.sh` sends SIGTERM to the verified wrapper
and native engine children, including engines left behind after the wrapper exits.
It reports success only when all have exited. `stop.sh --force` explicitly sends
SIGKILL to those verified processes; normal stops never escalate automatically.
If a process remains stuck even after SIGKILL, status stays `stopping` and the
command reports its PID instead of claiming VRAM was released. Unrelated GPU
processes are never stopped. `--timeout SECONDS` controls either command's wait;
startup timeout leaves a loading server running. Maya model management and boot
services are off.

### Sleep protection

Every managed start acquires a logind `sleep` inhibitor in `block` mode before
launching the server. Normal suspend/hibernate requests are blocked while the
model is loading, ready or stopping. A separate guardian retains the inhibitor
and asset locks if the wrapper exits with a native engine still running; it
releases them only after both have exited. `status.sh` reports
`sleep_inhibitor.held`; successful stop waits for the guardian to release it.
Startup refuses to load a model if the inhibitor cannot be acquired or sleep is
already in progress. A healthy server without its guardian reports `unprotected`
and must be stopped before starting again.

The controller requires systemd-logind and `python3-dbus` for its system Python.
No boot service or global sleep setting is installed. Shutdown/reboot and display
blanking are not inhibited. Stop the model before sleeping; do not override the
inhibitor with privileged/forced sleep commands. This protects managed starts,
not engines launched outside the controller, and is not a fix for NVIDIA driver
suspend/resume faults.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests use tiny fixtures and a fake HTTP server, not model allocations. Run GPU
checks sequentially, only for the selected recipe. Requires Linux, Python 3.10+,
NVIDIA drivers and the configured recipe environments.
