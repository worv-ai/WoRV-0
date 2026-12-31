# WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations

MAUM.AI · Seoul National University · KAIST · ETH Zurich · [Authors](#citation)

[![Project page](https://img.shields.io/badge/Project-Page-036b70?style=flat-square)](https://worv-ai.github.io/worv-0/)
[![Paper](https://img.shields.io/badge/arXiv-2612.47164-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.47164)
[![Robot control](https://img.shields.io/badge/Hugging%20Face-WoRV--0--9B-e9ad28?style=flat-square)](https://huggingface.co/worv-ai/WoRV-0-9B)
[![Embodied reasoning](https://img.shields.io/badge/Hugging%20Face-WoRV--0--9B--Base-e9ad28?style=flat-square)](https://huggingface.co/worv-ai/WoRV-0-9B-Base)
[![LIBERO dataset](https://img.shields.io/badge/🤗_Dataset-LIBERO-FFD21E?style=flat-square)](https://huggingface.co/datasets/worv-ai/WoRV-0-LIBERO)
[![RoboMME dataset](https://img.shields.io/badge/🤗_Dataset-RoboMME-FFD21E?style=flat-square)](https://huggingface.co/datasets/worv-ai/WoRV-0-RoboMME)

**WoRV-0 is a 9B vision-language model that learns to remember, reason and act from simulated demonstrations.** It controls a robot through text, keeping observations, decisions and executable actions in one conversation throughout each episode.

[![WoRV-0 training, control interface and benchmark results](assets/overview.png)](https://worv-ai.github.io/worv-0/)

## News

- **Dec 31, 2026** · [LIBERO and RoboMME demonstrations](#datasets) and evaluation code for [LIBERO, LIBERO-PRO](docs/libero.md) and [Mind2Act World](docs/mind2act.md) are available.
- **Dec 30, 2026** · We released both checkpoints, inference code and the [RoboMME evaluation scripts](docs/robomme.md).

## How it works

- **Memory and reasoning.** At each decision, WoRV-0 sees camera images, the robot state and feedback from the previous action. It records what it learned and revises its plan in the same conversation.
- **Adaptive Keypose.** The model writes a short sequence of gripper poses and specifies when to check progress. An executor turns these poses into joint commands and returns control to the model when an event occurs or a deadline passes.
- **Learning from simulation.** Our data engine records what the expert observed, remembered and decided alongside each action. We trained WoRV-0 on 26K demonstrations from three simulated environments in 401 H200 GPU-hours.

### Which button moves the slider up?

In this Mind2Act World task, the robot can try four unlabelled buttons before it sees the target. Then the slider resets. WoRV-0 remembers that the third button moves the slider right and works out which button moves it up.

<p align="center">
  <a href="assets/mind2act-slider.gif"><img src="assets/mind2act-slider.gif" width="640" alt="WoRV-0 presses buttons with both arms and moves the yellow slider to the green target."></a>
</p>

Clean validation, accelerated playback. [Explore other rollouts with model responses](https://worv-ai.github.io/worv-0/#talk).

## Results

The same WoRV-0-9B checkpoint produced all four results in the [technical report](https://arxiv.org/abs/2612.47164).

| Benchmark | Capability | Evaluation | Result |
|---|---|---|---:|
| RoboMME | Memory | 800 test episodes | **93.1%** success |
| Mind2Act World | Reasoning and control | 900 Clean validation layouts | **33.8** overall · **56.7** Mind |
| LIBERO | Manipulation | 2,000 trials | **89.8%** success |
| LIBERO-PRO | Generalization | 8,000 perturbed trials | **71.5%** success |

On the same 60 LIBERO-PRO trials, model inference averaged **6.78 seconds per episode** for WoRV-0 (one H100) and 143.5 seconds for PEAR-Go (two H100s), including failed trials.

[Benchmark breakdowns](https://worv-ai.github.io/worv-0/#results)

## Checkpoints

| Model | Starting point | Use |
|---|---|---|
| [WoRV-0-9B](https://huggingface.co/worv-ai/WoRV-0-9B) | WoRV-0-9B-Base | Robot control with visual feedback |
| [WoRV-0-9B-Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base) | Qwen3.5-9B | Embodied reasoning over images and video |

## Datasets

We released **24,902 expert demonstrations** from two of the three training environments. Each episode pairs camera views and robot state with the expert’s reasoning and Adaptive Keypose commands.

| Dataset | Tasks | Demonstrations | Control decisions |
|---|---:|---:|---:|
| [WoRV-0-LIBERO](https://huggingface.co/datasets/worv-ai/WoRV-0-LIBERO) | 40 | 8,963 | 95,643 |
| [WoRV-0-RoboMME](https://huggingface.co/datasets/worv-ai/WoRV-0-RoboMME) | 16 | 15,939 | 187,097 |

RoboMME also includes 149,748 turns where the expert watches a video before acting. Mind2Act World demonstrations are outside this release.

[Inspect a decision without downloading videos, or load both camera views](docs/data.md).

## Quick start

From the repository root, [ask a visual question](docs/base.md) with **WoRV-0-9B-Base** or run **WoRV-0-9B** in [LIBERO](docs/libero.md), [RoboMME](docs/robomme.md) or [Mind2Act World](docs/mind2act.md).

`uv sync` sets up the GPU model server and evaluation clients on the host. LIBERO, LIBERO-PRO and RoboMME run their simulators in Docker. Mind2Act uses a separate Isaac Sim environment.

### RoboMME example

Run one RoboMME episode with [uv](https://docs.astral.sh/uv/), Docker and an NVIDIA GPU with room for 18 GB of weights plus the KV cache.

```bash
git clone https://github.com/worv-ai/WoRV-0
cd WoRV-0
uv sync
docker pull ghcr.io/worv-ai/vla-evaluation-harness-public/robomme:0.11.0

bash scripts/eval_robomme.sh --gpus 0 --sims-per-gpu 1 \
    --tasks MoveCube --episodes 1 --out runs/smoke
```

The script starts the model server and simulator. Check `runs/smoke/results.json` for the score and `runs/smoke/traces/` for the model’s responses.

## Documentation

| Task | Checkpoint | Guide |
|---|---|---|
| Control a robot with text | [WoRV-0-9B](https://huggingface.co/worv-ai/WoRV-0-9B) | [Serve with vLLM](docs/inference.md) |
| Answer questions about a scene | [WoRV-0-9B-Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base) | [Run with Transformers](docs/base.md) |
| Evaluate on LIBERO and LIBERO-PRO | WoRV-0-9B | [Run a Franka Panda rollout](docs/libero.md) |
| Evaluate on RoboMME | WoRV-0-9B | [One episode or the full test split](docs/robomme.md) |
| Evaluate on Mind2Act World | WoRV-0-9B | [Run a dual-arm X5 layout](docs/mind2act.md) |

## Citation

<details><summary>Authors and affiliations</summary>

Suhwan Choi<sup>\*2</sup>, Jaeyoon Jung<sup>\*1</sup>, Seonghu Jeon<sup>\*1,3</sup>, Woojin Cheong<sup>\*1,2</sup>, MinSeo Kim<sup>\*1,2</sup>, Tongmin Kim<sup>1,3</sup>, Jin Hyeon Kim<sup>1,3</sup>, Junsu Kim<sup>1,3</sup>, Kyochul Jang<sup>2</sup>, Junhyeok Choi<sup>1,2</sup>, Hyunkoo Lee<sup>1,3</sup>, Seungryong Kim<sup>†3</sup>, Youngjae Yu<sup>†2</sup>, Sunghwan Hong<sup>\*†4</sup>, Yunsung Lee<sup>\*†1</sup>

<sup>1</sup>MAUM.AI &nbsp;&nbsp; <sup>2</sup>Seoul National University &nbsp;&nbsp; <sup>3</sup>KAIST &nbsp;&nbsp; <sup>4</sup>ETH Zurich<br>
<sup>\*</sup>Core contributors &nbsp;&nbsp; <sup>†</sup>Corresponding authors

</details>

```bibtex
@article{choi2026worv,
  title={WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations},
  author={Choi, Suhwan and Jung, Jaeyoon and Jeon, Seonghu and Cheong, Woojin and Kim, MinSeo and Kim, Tongmin and Kim, Jin Hyeon and Kim, Junsu and Jang, Kyochul and Choi, Junhyeok and Lee, Hyunkoo and Kim, Seungryong and Yu, Youngjae and Hong, Sunghwan and Lee, Yunsung},
  journal={arXiv preprint arXiv:2612.47164},
  year={2026}
}
```

## Acknowledgements

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2026-25522885, Development of a World Foundation Model for Training and Deployment of Physical AI Systems).

This project is a collaboration between [MAUM.AI](https://maum.ai/), [Seoul National University](https://www.snu.ac.kr/), [KAIST](https://www.kaist.ac.kr/) and [ETH Zurich](https://ethz.ch/). Visit [WoRV Research](https://worv-ai.github.io/) for more work on robotic foundation models.

## License

The source code in this repository, the model weights for [WoRV-0-9B](https://huggingface.co/worv-ai/WoRV-0-9B) and [WoRV-0-9B-Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base), and both [released datasets](#datasets) are licensed under the [Apache License 2.0](LICENSE).
