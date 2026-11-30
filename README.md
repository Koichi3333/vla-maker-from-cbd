<div align="center">

# vla-maker-from-cbd

**Build an AI model that moves a humanoid (a VLA) from human motion data (CBD).**

**No GPU machine needed.** The smoke test runs on a CPU, and the 3B model trains and evaluates on a Colab A100
driven from your terminal — a Codespace in the browser is enough. [Three commands to start →](#run-it--no-gpu-machine-needed)

[![smoke-test](https://github.com/Koichi3333/vla-maker-from-cbd/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/Koichi3333/vla-maker-from-cbd/actions/workflows/smoke-test.yml)
[![No GPU machine needed](https://img.shields.io/badge/GPU-Colab%2C%20from%20your%20terminal-F9AB00?logo=googlecolab&logoColor=white)](#run-it--no-gpu-machine-needed)

[日本語](README.ja.md) · **[Run it — no GPU](#run-it--no-gpu-machine-needed)** · [Results](docs/results.md) · [Contributing](CONTRIBUTING.md) · [Common Behavior Data](https://github.com/Koichi3333/common-behavior-data)

<img src="docs/media/hero_video_to_vla.gif" width="544" alt="Left: a person on a chair reaches for a glass on a table and drinks, with the tracked skeleton overlaid. Right: the simulated humanoid driven by the VLA reaches for a magenta glass and brings it to its mouth">

*Left: an ordinary video turned into body-motion data (CBD).<br>
Right: the VLA trained on CBD, told "a seated person picks up a glass from the table, drinks from it, and puts it back". It reaches for the glass (magenta) and brings it to its mouth.*

<sub>The left is a sample from [Common Behavior Data](https://github.com/Koichi3333/common-behavior-data); that person is not in the training data.
The right is a kinematic MuJoCo simulation (poses played back in sequence, no forces computed). There are no fingers; the glass attaches to the hand once the hand reaches it.
Until the hand reaches the glass, an outside planner shows it the way (guidance); the lift to the mouth comes from the model itself.
This is one of 12 trials of this scene; in the other 11 the glass stops at chin height or below.
Small jitter in the motion is smoothed afterwards with [`vla/smooth_motion.py`](vla/smooth_motion.py).</sub>

</div>

---

A **VLA** (vision-language-action model) takes a camera image and a text instruction and outputs body motion.
This repository builds its training data from **Common Behavior Data (CBD)**, an open format that records human motion
as bone rotations, independent of any particular body (a person, a robot or an avatar).

The whole thing is three steps:

1. **Turn human video or mocap into CBD** (the generators in [common-behavior-data](https://github.com/Koichi3333/common-behavior-data))
2. **Turn CBD into training data and fine-tune NVIDIA GR00T N1.7** (this repository)
3. **Turn the model's motion back into CBD and retarget it to a robot or avatar** (CBD's adapters)

The model does not output a robot's joint angles. It outputs **CBD bone rotations directly** (19 bones plus the hip position,
117 numbers per frame). So putting the motion on a MuJoCo humanoid, a Unitree G1 or a VRM avatar
**needs no retraining for each body**.

<a href="https://github.com/Koichi3333/common-behavior-data/blob/main/docs/media/CBD_Technical_Concept_Deck.pdf"><img src="docs/media/cbd_concept_deck.png" width="640" alt="Common Behavior Data technical concept: Motion + Gap, adapting to different bodies. CBD holds behavior on a shared timeline; each adapter fits a new body and records the differences that remain."></a>

*The CBD concept in one page ([PDF](https://github.com/Koichi3333/common-behavior-data/blob/main/docs/media/CBD_Technical_Concept_Deck.pdf)).*

> **Status: research preview, looking for collaborators.** Everything runs end to end, and every number below is measured.
> Several hard problems are still open, and they are listed [below](#help-wanted) on purpose.

## Help wanted

This is a one-person project so far. These are the places where your work would move it the most.
Each one can be taken on by itself. Comment on (or open) an issue to claim one; see [CONTRIBUTING.md](CONTRIBUTING.md).

| | Problem | Why it matters | Needs a GPU? |
| --- | --- | --- | --- |
| 🔴 | [#1](https://github.com/Koichi3333/vla-maker-from-cbd/issues/1) **Close the gap between guided and unguided reaching.** With an outside planner showing the hand the way while the model runs (inference-time guidance), the hand reaches the object 0.93 of the time. The model alone still turns the hand toward the object, but reaches it only about half as often (0.51). Better training, better guidance, or both are welcome | Better guidance makes the usable form more reliable now; a model that needs less help works with simpler planners | Training: yes (A100, ~30 CU per try). Guidance: one evaluation ~1.4 CU |
| 🔴 | [#2](https://github.com/Koichi3333/vla-maker-from-cbd/issues/2) **Record scenes with objects and contribute them as CBD.** Film seated or standing object handling from a fixed camera and convert it with the CBD video generator | Data is what is missing most, and only data you own leads to a model that can be used commercially | No |
| 🟠 | [#3](https://github.com/Koichi3333/vla-maker-from-cbd/issues/3) **Beat "just hold the current pose" at predicting video motion (H-3).** When asked to continue clips made from video, the best error so far is 5.53°, still worse than the 5.05° of simply holding the current pose | It is the test that cannot be gamed: does the model actually predict human motion? | Yes (~1 CU) |
| 🟠 | [#4](https://github.com/Koichi3333/vla-maker-from-cbd/issues/4) **Run on GPUs other than Colab.** Port `colab/vm_*.sh` to a local GPU, RunPod, Lambda or Modal | Today every run needs a browser click to connect Google Drive | Your own |
| 🟡 | [#5](https://github.com/Koichi3333/vla-maker-from-cbd/issues/5) **Check with physics.** Replay the generated G1 motion in a simulator that computes contact and gravity (Isaac, MuJoCo with contacts) and report what breaks | Everything so far is kinematic (poses in sequence, no forces) | Optional |
| 🟡 | [#6](https://github.com/Koichi3333/vla-maker-from-cbd/issues/6) **Add fingers.** CBD has no finger bones yet, so "holding" is a check of whether the hand is close to the object | Real grasping needs fingers | No |
| 🟢 | [#7](https://github.com/Koichi3333/vla-maker-from-cbd/issues/7) **Translate log messages.** Code comments are in English, but many printed messages and command-line help texts are still in Japanese | Lowers the barrier for everyone else | No |

New to the project? Run the [CPU smoke test](#1-cpu-smoke-test-no-gpu-no-weights) first, then pick a 🟢 item.

## How it fits together

```
 your video ─┐                         (common-behavior-data)
 mocap ──────┼──► CBD clip ──────────────────────────────────────────────┐
             │    19 bone rotations, root, objects, captions             │
             │                                                           ▼
             │    vla/cbd_to_lerobot.py · vla/video_to_lerobot.py   CBD adapters
             │      117-d state/action (6D rotations) + caption     MuJoCo · Isaac G1 · VRM
             │    vla/humanml3d_to_video.py · render_with_objects.py     ▲
             │      256 px MuJoCo render of the body (+ object proxies)  │
             ▼                                                           │
        LeRobot dataset ──► GR00T N1.7 fine-tune (action head) ──► 117-d actions
                                     ▲                                   │
              goal ─► planner ─► inference-time guidance (vla/groot_guidance.py)
              ▲                                              vla/state_to_cbd.py
   VLM points at the object in the same image (vla/vlm_target.py, vla/vlm_goal_depth.py)
```

- **The model outputs CBD skeleton motion, not robot motion.** Retargeting to a robot happens after the model,
  in CBD's adapters. Swapping the robot means no new data and no retraining.
- **The model sees a re-rendered frame, not the original video.** It is a neutral MuJoCo body in the same pose,
  plus simple stand-ins for objects (cylinders, boxes). People's faces and rooms never enter the training data.
- **The VLM picks the object; the VLA moves the body.** A VLM (a language model that can read images; here Gemini Robotics-ER)
  points at the requested object in the frame. That point becomes a 3D goal, a planner draws a path for the hand, and while the
  VLA generates motion, the arm is pulled toward that path (inference-time guidance).
  The VLM decides what to reach, the planner decides where the hand goes, and the VLA produces the body motion around it.
  Changing the goal needs no retraining. This combination is what this repository calls the "usable form".

## What works today

**In short: combined with guidance, the hand reaches the object about 9 times in 10, wherever the object is placed, even when the goal is the point a VLM picked. Without guidance (the model alone), the hand turns toward the object but reaches it only about half the time; today, guidance is what turns that sense of direction into reaching the object.**

We took 7 scenes not used in training, placed the object in 3 positions (original / shifted 25 cm / mirrored to the other side),
and ran each 4 times. Measured in a kinematic MuJoCo simulation.

| | Guided, goal = true position | Guided, goal = position the VLM picked | Unguided (model alone) | Pass bar |
| --- | ---: | ---: | ---: | ---: |
| Hand came within 10 cm of the object: original / shifted / mirrored | 1.00 / 1.00 / 0.89 | **1.00 / 1.00 / 0.89** | 0.86 / 0.86 / 0.61 | |
| Hand moved toward the object shown: shifted / mirrored | 1.00 / 1.00 | 1.00 / 1.00 | 0.96 / 0.71 | ≥ 0.7 |
| Hand reached the object ("held") | 0.94 | 0.93 | 0.51 | |
| When the object moves, does the hand's endpoint follow? (H-4 slope; closer to 1 = follows more closely) | +0.613 | – | +0.577 | ≥ 0.5 |
| Error predicting the original motion (HumanML3D): does mixing in video hurt it? (H-1; lower is better) | 9.55° | same weights | 9.32° | ≤ 9.65° |

<sub>"Guided" is `checkpoint-47000` with the arm H action head, run with guidance strength fk 0.3. This repository calls it the "usable form".
"Unguided" is arm J (an action head trained for 30,000 steps) run without guidance.</sub>

- The VLM picked the requested object in **all 378** questions, including scenes with a look-alike distractor.
- Mixing video-derived CBD into up to about half of the training data does **not** make the original motion prediction worse (H-1).
- Generated walking carries over to a Unitree G1 through the CBD adapter, with a smaller median direction error than the motions it learned from (0.96° vs 1.54°).

**What we cannot claim yet:**

- Success in a physics simulator or on a real robot (everything so far is kinematic)
- Grasping with fingers ("held" means the hand came within reach and the object was attached to it)
- That the VLA alone, without guidance, reaches objects precisely
- Beating "just hold the current pose" at predicting video motion (H-3)

Every number is in [docs/results.md](docs/results.md) (English summary) and [docs/results.ja.md](docs/results.ja.md) (full record, Japanese).

<img src="docs/media/reach_three_positions.gif" width="720" alt="The same scene with a magenta glass at three positions (original, shifted 25 cm, mirrored to the other side); the hand goes to the glass each time, and the glass moves with the hand once it is reached">

*Same instruction and same starting pose; only the position of the glass (magenta) changes. Each time, the hand goes where the glass is, and once it is reached the glass moves with the hand.*

<sub>Kinematic MuJoCo simulation, guided. The reach target is the point a VLM picked from the image (not drawn).
Smoothed afterwards with [`vla/smooth_motion.py`](vla/smooth_motion.py), as above.</sub>

<img src="docs/media/g1_walk.gif" width="360" alt="Generated 'a person walks forward' retargeted to a Unitree G1"> <img src="docs/media/gen_crawl.gif" width="360" alt="Generated 'a person crawls on the floor'">

*Left: motion generated from "a person walks forward", put on a G1 (kinematic). Right: "a person crawls on the floor".<br>
The right sentence is not in the training data, and only 16 training clips show crawling at all.*

## Run it — no GPU machine needed

**You do not need a GPU of your own, a CUDA install or a cloud project to run this repository.** You need a Google
account and a terminal, and the terminal can be a GitHub Codespace in your browser. GR00T N1.7 trains and evaluates
on a Google Colab A100 that you start, drive and stop from that terminal with the official
[Colab CLI](https://github.com/googlecolab/google-colab-cli), and give back when you are done.

```text
your terminal  (Codespace · laptop · SSH)            Google Colab VM
  colab-cli/setup.sh       once
  colab-cli/auth.sh        once  ───────────────►  sign in with your Google account
  colab/start.sh infer x         ───────────────►  get an A100, upload the code, build the GR00T environment
  (approve Drive in a browser)   ───────────────►  weights from Hugging Face, data from Drive
  colab/go.sh infer x            ───────────────►  evaluation (or training) runs detached
  colab download                 ◄───────────────  results come back as files
  colab stop                     ───────────────►  the VM is released
```

| Step | Runs on | GPU and cost |
| --- | --- | --- |
| [CPU smoke test](#1-cpu-smoke-test-no-gpu-no-weights) | a laptop, a Codespace, GitHub Actions | none, free |
| [`colab-cli/smoke_test.sh`](colab-cli/) (the CLI end to end) | a Colab CPU runtime | none, free tier |
| Inference and evaluation | a Colab A100, from the CLI | ~20 min and ~1.4 CU per goal file |
| Continued training | a Colab A100, from the CLI | ~1.5 h and ~9 CU for 5,000 steps |

A100s need a paid Colab plan (about 5.3 CU an hour). A free T4 cannot train GR00T N1.7 (flash-attn 2 needs Ampere or newer).

### Start here: [`colab-cli/`](colab-cli/)

It has the same layout and commands as in [Common Behavior Data](https://github.com/Koichi3333/common-behavior-data),
so a machine that ran the CBD generator runs this too. From the repository root:

```bash
colab-cli/setup.sh        # install uv + google-colab-cli 0.7.5 (safe to re-run)
colab-cli/auth.sh         # sign in once per machine — the page opens in your browser
colab-cli/smoke_test.sh   # start a CPU VM, run code, fetch a file, stop it (~1 min)
```

Then [run the usable form on Colab](#2-run-the-usable-form-on-colab) or [continue training](#3-continue-training).

| Next, if you want to… | Read |
| --- | --- |
| Know what each step needs and costs | [What each step needs](colab-cli/README.md#what-each-step-needs) |
| Know what differs between a Codespace and your own machine (sign-in, `HF_TOKEN`, what a rebuild deletes) | [Cloud or local](colab-cli/README.md#cloud-or-local-what-differs) |
| Avoid the traps (a VM left running, the 60-minute token, allocations that vanish after ~25 min) | [Five rules](colab-cli/README.md#five-rules) · [docs/colab.md](docs/colab.md) |
| Let Claude Code drive it | [`colab-cli/CLAUDE.md`](colab-cli/CLAUDE.md); a hook in [`.claude/settings.json`](.claude/settings.json) warns about any session still running |

What has actually run this way: on `google-colab-cli` 0.7.5 in a Codespace, 500 training steps and two evaluations
on an A100, end to end (2026-11-05). Since the tools moved into `colab-cli/`, `smoke_test.sh` and one A100
evaluation have passed too (2026-11-09; same numbers as the table above). With the weights downloaded from Hugging
Face instead of Drive (`WEIGHTS=hf`, the default), one A100 evaluation gave the same numbers again (2026-11-19). Full status:
[`colab-cli/README.md`](colab-cli/README.md#status--what-has-and-has-not-been-run).

## Quick start

### 1. CPU smoke test (no GPU, no weights)

It swaps the real model for a fake one that just holds the current pose, and checks that guidance, evaluation,
attaching objects to the hand and video output all run. It takes a few minutes on a laptop.

Rendering uses OSMesa (software OpenGL), so install it first (`sudo apt-get install libosmesa6` on Debian/Ubuntu).

```bash
pip install -r requirements.txt
MUJOCO_GL=osmesa python3 tests/smoke_test.py head          # guidance pulls the hand onto the planned path (17.8 cm → 0)
MUJOCO_GL=osmesa python3 tests/smoke_test.py rollout       # 2 scenes × 60 frames, writes mp4 + trajectories to work/smoke/
MUJOCO_GL=osmesa python3 tests/smoke_test.py rollout vlm   # same, with goals from the VLM
```

### 2. Run the usable form on Colab

You need four things:

- A Colab plan with A100 access
- The Colab CLI, installed and signed in with `colab-cli/setup.sh` and `colab-cli/auth.sh` ([above](#run-it--no-gpu-machine-needed))
- A Hugging Face token whose account has accepted the terms of `nvidia/GR00T-N1.7-3B` and of [our weights](#weights) (`HF_TOKEN`, as a Codespaces secret or, short-lived, via `python3 colab-cli/tools/colab_secrets.py --set HF_TOKEN`; `colab/start.sh` hands it to the VM. [Details](colab-cli/README.md#a-short-lived-hf_token))
- `data/b3_dataset.tar` (the rendered HumanML3D data) in your Google Drive. You build it yourself from AMASS with
  `colab/go.sh data`, since AMASS-derived data cannot be redistributed ([docs/data.md](docs/data.md))

```bash
bash colab/start.sh infer myrun        # creates an A100 session, uploads code, stops at the Drive consent URL
# open the URL in /tmp/dm_url.txt, approve
bash colab/go.sh infer myrun           # ~20 min per goal file, ~1.4 CU
colab download -s myrun /content/run/results.tgz work/myrun/results.tgz
colab stop -s myrun                    # always stop it
```

[docs/colab.md](docs/colab.md) covers the Colab traps. The main three: tokens expire after 60 minutes, the GPU allocation
disappears after about 25 minutes without traffic, and copies to Drive report success before the upload finishes.
The scripts handle all three; the doc explains why.

### 3. Continue training

This is how arm H (the action head of the usable form) was made: start from `checkpoint-47000`, mix object-bearing CBD into
HumanML3D (mocap motion data) (`DUP=40` ≈ 50% of frames), and train the action head (the part that outputs motion).

```bash
bash colab/start.sh train t1                           # VIDEO_DATA=<your LeRobot dataset> to use your own clips
STEPS=5000 DUP=40 RUN=t1 bash colab/go.sh train t1     # ~1.5 h, ~9 CU; weights land in Drive runs/t1/
ACTION_HEAD=runs/t1/action_head.safetensors bash colab/go.sh infer ...   # evaluate your head in the usable form
```

### 4. Bring your own CBD

1. Record a clip and run the human-capture notebook in
   [common-behavior-data](https://github.com/Koichi3333/common-behavior-data) (`examples/human-capture`).
   Add the Colab secret `GEMINI_API_KEY` to get captions; without it, write them yourself in step 3.
2. Unzip each zip the notebook gives you into its own folder. The folder name becomes the clip name:
   `unzip cbd_dataset.zip -d work/my_clips/IMG_0001` (the converter finds `04_behavior_dataset/` at the top or under `output/`)
3. Run `python3 vla/video_to_lerobot.py --cbd-dir work/my_clips --out work/my_video`. It writes the 117-d
   LeRobot dataset and prints every clip it left out and why: no caption (add `--caption "IMG_0001=a person waves."`)
   or a pose found in under 90% of the frames (`--min-pose-coverage`).
4. Train with `VIDEO_DATA=work/my_video bash colab/start.sh train ...`.

Object states come from the hand the notebook writes on the primary object (`held_by`); for zips made before it did,
from the per-frame phase and hand: Grasp / Carry (and Hold / Toss / Catch for a toss) put the primary object in that hand,
Flight hides it. The object is drawn as a simple proxy shape (ball, cup, bottle, bowl,
book, phone); other labels are not drawn, and a clip in which nothing is ever held gets no object. The unzipped `source/` folder holds your original video;
the converter does not read it, so do not commit or share it by accident.

Mocap or any other CBD source goes through `vla/cbd_to_lerobot.py` the same way.

## Repository layout

| Path | What |
| --- | --- |
| `vla/` | Everything that runs: CBD ↔ LeRobot conversion, rendering, the GR00T modality config, evaluation, guidance, VLM goals |
| `colab-cli/` | Colab CLI install, sign-in and end-to-end check (`setup.sh` / `auth.sh` / `smoke_test.sh`) and helpers (secrets, pty wrapper, session re-attach, CU balance). Same layout as CBD |
| `colab/` | `start.sh` / `go.sh` (Codespace side), `vm_train.sh` / `vm_infer.sh` / `vm_data.sh` (VM side), `watch.sh`, `autostop.sh` |
| `data/video_reach/` | Object-bearing clips: 24 real (the author's own videos; 13 train, 11 kept aside for evaluation) + 647 synthetic reaches made with guidance, 671 episodes, no images |
| `data/eval/` | Evaluation specs: the 7 evaluation scenes, 7 training-side scenes, the goals the VLM picked |
| `data/stats/` | Normalization statistics of `checkpoint-47000` (used by guidance and the smoke test) |
| `tools/` | Hugging Face metadata, the README GIFs |
| `tests/smoke_test.py` | The CPU smoke test above |
| `hf/README.md` | Model card of the Hugging Face repository |
| `hf_dataset/README.md` | Dataset card of the Hugging Face dataset (the 647 synthetic clips; built with `tools/make_hf_dataset.py`) |
| `docs/` | Results, training data and its terms (`data.md`), Colab operations, media |

## Weights

The usable form is made of two weight files. Both are derived from GR00T N1.7 (3B parameters).

- `checkpoint-47000`: the full fine-tuned checkpoint, ~12 GB without optimizer state.
- `action_head_bf16_v12e_armH.safetensors`: the arm H action head, 3.2 GB.

They are public on Hugging Face at **[Koichi3333/vla-maker-from-cbd](https://huggingface.co/Koichi3333/vla-maker-from-cbd)**.
To download them, log in to Hugging Face and agree to the terms below (non-commercial research or evaluation only); access is gated.

The Colab scripts download both from there with your `HF_TOKEN` (`colab/vm_fetch_base.py`), so they need no copy in Drive.
`colab/go.sh` checks the access with one small file before the ~15 GB download. `WEIGHTS=drive` reads them from Drive
under `MyDrive/VLA/VLA_1_0/` instead (`ckpt/checkpoint-47000/`, `v12e/…armH.safetensors`; set `DRIVE=` to change that).
An action head you trained yourself (`ACTION_HEAD=runs/<run>/action_head.safetensors`) is always read from Drive,
and so is `data/b3_dataset.tar`.

- Re-upload from Drive to Hugging Face: `colab/hf_upload.sh` (the model card is `hf/README.md`)
- Rebuild the rendered training data `b3_dataset.tar`: `colab/go.sh data`. The HumanML3D it starts from is something you build yourself from AMASS ([docs/data.md](docs/data.md))

## License

**In short: the code is free to use (Apache-2.0). The weights and the training data are for non-commercial use (research or evaluation) only.**

- **Code** in this repository: Apache License 2.0 ([LICENSE](LICENSE)).
- **The left half of `docs/media/hero_video_to_vla.gif`** comes from the Common Behavior Data sample video and is not covered by
  this repository's license; see that repository's [THIRD_PARTY_NOTICES.md](https://github.com/Koichi3333/common-behavior-data/blob/main/THIRD_PARTY_NOTICES.md).
- **GR00T N1.7 and the weights derived from it**: GR00T N1.7's model card names the **NVIDIA Open Model License**, but the
  `LICENSE` file shipped with it is the non-commercial **NVIDIA License**. To satisfy both, the weights are distributed for
  non-commercial use (research or evaluation) only. The terms are in the model repository's `NOTICE` (source: [`hf/NOTICE`](hf/NOTICE)).
  **Built on NVIDIA Cosmos**: the part that reads images and language (the backbone) is Cosmos-Reason2-2B.
- **Training data**: HumanML3D/AMASS and SMPL (used to fit the torso in video clips) are licensed for
  **non-commercial research**, and so are the weights trained on them and `data/video_reach/`. Training for non-commercial
  research is allowed, but AMASS-derived motion data must never be redistributed, so each user obtains it from AMASS directly.
  Commercial use needs data you own, which is exactly why contributed CBD clips matter.
  See [docs/data.md](docs/data.md) and [data/README.md](data/README.md).

## Citation

If you use this work, please also cite what it is built on: **AMASS**, **SMPL**, **HumanML3D**, **HumanAct12** and **GR00T N1**.
The AMASS and SMPL licenses require citing their papers in any publication that uses them. BibTeX: [docs/data.md](docs/data.md#citations).

## Acknowledgements

NVIDIA Isaac GR00T (Built on NVIDIA Cosmos) · HumanML3D · AMASS · SMPL · MuJoCo · LeRobot · SAM 2 · MediaPipe · ROMP · Gemini Robotics-ER.
