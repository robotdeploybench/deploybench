# Inference

[Local policy](#run-a-robot-policy) · [LLMs and APIs](#llms-and-apis) · [Your own endpoint](api.md#http-policy)

## Run a robot policy

From the [checkout](index.md#quickstart), run MolmoAct2 on Box Packing for
15 simulated seconds. You need an NVIDIA GPU and about 22 GB of disk space
for the weights. The first run downloads and executes pinned model code.

```bash
uv sync --locked --python 3.12 --extra molmoact2
source .venv/bin/activate
deploybench molmoact2 --task BoxPacking-v0 --seconds 15 --seed 0 \
  --prompt "Pack the boxes into the open carton." --out runs/molmo
deploybench verify runs/molmo
```

Read `runs/molmo/summary.json` for performance. Verification checks the log.
Without a GPU, try the [local HTTP example](api.md#http-policy).

### Presets and checkpoints

For another local model, change the extra, command and output directory. [Checkpoint pins](https://github.com/robotdeploybench/deploybench/blob/main/configs/policies/hub.lock.json)
include revisions and auxiliary weights. Check access and licensing before use.

| Preset | Native checkpoint | Runtime |
|---|---|---|
| `molmoact2` | `allenai/MolmoAct2` | Transformers |
| `pi05` | `wz7in/pi05_base` | OpenPI worker |
| `groot` | `nvidia/GR00T-N1.7-3B` | Isaac-GR00T worker |
| `lingbot` | `robbyant/lingbot-vla-v2-6b` | CUDA 12.8, BF16 |
| `g05` | `RoboColosseum/yam-g0.5` | CUDA, isolated worker |
| `dream1` | `dreamlabs/dream-1-beta` | Paid API |

??? example "Install a separate worker for π0.5 or GR00T"

    === "π0.5"

        The base model uses ALOHA conventions for YAM. Set `OPENPI_PYTHON`
        for an existing environment or install the pinned worker from the checkout.

        ```bash
        git clone https://github.com/Physical-Intelligence/openpi.git ../frameworks/openpi
        (
          cd ../frameworks/openpi
          git checkout 42f110d07f5b48fbb2d1bc266e513b643f49416f
          git submodule update --init --recursive
          GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
        )
        ```

    === "GR00T"

        Install FFmpeg 4–7. Set `GROOT_PYTHON` to reuse an existing worker
        or install the pinned checkout. The base model uses the XDOF interface.

        ```bash
        git clone https://github.com/NVIDIA/Isaac-GR00T.git ../frameworks/Isaac-GR00T
        (
          cd ../frameworks/Isaac-GR00T
          git checkout 83485ee431d67abd90f3d7032e917df368bef05f
          uv sync --locked --python 3.12
        )
        ```

??? example "Use a YAM Open Track fine-tune"

    These profiles use [separate weights](https://github.com/robotdeploybench/deploybench/blob/main/configs/policies/hub.lock.json)
    and normalization. Use a trusted cache.

    ```bash
    uv sync --locked --python 3.12 --extra evaluation --extra molmoact2
    source .venv/bin/activate
    deploybench yam download molmoact2
    deploybench yam verify molmoact2
    deploybench evaluate --settings configs/yam5.yaml --model molmoact2 --dry-run
    ```

## LLMs and APIs

Preview a hosted model without API calls or weights.

```bash
uv sync --locked --python 3.12 --extra evaluation
source .venv/bin/activate
deploybench evaluate --model gpt-6.3-astra --dry-run
```

| Provider | `--model` | Private credential |
|---|---|---|
| OpenAI | `gpt-6.3-astra` | `OPENAI_API_KEY` |
| Anthropic | `claude-fable-5.2`, `claude-opus-5.5` | `ANTHROPIC_API_KEY` |
| OpenRouter | `gemini-4-neon`, `grok-4.7` | `OPENROUTER_API_KEY` |
| Dream Labs | `dream-1` | [Dream SDK](https://platform.dreamlabs.ai/setup-api) |

Keep API keys in a private [`.env`](https://github.com/robotdeploybench/deploybench/blob/main/.env.example).
Live inference sends observations to the provider and can incur charges.
Check [budgets and controls](evaluation.md#before-live-inference) first.

??? warning "Run one hosted model (paid)"

    Copy `configs/benchmark.yaml` to `preview.yaml` and review the budget.
    Inspect the plan again with your settings before running the last command.

    ```bash
    deploybench evaluate --model gpt-6.3-astra --settings preview.yaml --dry-run
    deploybench evaluate --model gpt-6.3-astra --settings preview.yaml --live --out runs/astra
    ```

??? warning "Run Dream-1 directly (paid)"

    Configure `~/.dreamlabs/credentials` and set a provider limit.
    Direct calls bypass the `evaluate` budget. Use the evaluation environment above.
    Check camera views [at reset](assets/dream1-cameras.png) and [during release](assets/dream1-release.png).

    ```bash
    deploybench dream1 --task BoxPacking-v0 --seconds 1 --seed 0 \
      --prompt "Pack the boxes into the open carton." --out runs/dream
    deploybench verify runs/dream
    ```

### Check compatibility before loading weights

`deploybench info BoxFolding-v0` lists the mounted robots and compatible presets.
For native evaluation use `--task` once per environment. Omitting it selects
every registered task. Use `--robot` to require one mount across the sweep.
The planner rejects incompatible combinations before starting any model.

```bash
deploybench eval dream1 --task BoxFolding-v0 --robot aloha_bimanual --dry-run
deploybench eval pi05 g05 --task BoxPacking-v0 --task CamshaftTending-v0 --dry-run
```
