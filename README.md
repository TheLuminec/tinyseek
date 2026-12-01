# tinyseek

Train a tiny object detector for one text prompt ("backpack", "cup", "person") and run it on
an ESP32-S3 camera board, without hand-labeling training data:

```
text prompt
  -> generate   scene descriptions -> images from a local text-to-image model (ComfyUI)
  -> tone-match brightness / contrast / saturation pulled to the camera's (tinyseek.generate.camsim)
  -> label      an open-vocabulary teacher (OWLv2) draws the boxes
  -> distill    a 0.5 M-parameter CenterNet-style student, 192x192 input (or e.g. 256x192)
  -> quantize   quantization-aware training, int8 ESP-DL model (esp-ppq)
  -> deploy     Arduino sketch on a Freenove ESP32-S3 CAM: boxes on Serial, an LED and a web page
```

The only hand-labeled data are test photos from the board's own camera, used to measure the
result and never to train.

## Results (2026-11-29)

AP@0.5 on camera photos from sessions that no training step saw, mean of seeds 0-2 unless a
seed is named. Float numbers are the PyTorch model; int8 is the exported graph, which the board
reproduces bit for bit. The last row of each prompt is the model on the SD card.

| Prompt (test photos) | Training data | Input | Float | int8 after QAT |
|---|---|---|---|---|
| backpack (227 photos, 271 boxes) | COCO only, 6,910 images | 128 px | 0.161 | |
| | 1,000 synthetic | 192 px | 0.470 | 0.431 |
| | 2,000 synthetic | 192 px | 0.489 | 0.455 |
| | 2,000 synthetic | 256x192 | 0.535 | 0.505 |
| | 3,000 synthetic, two generators | 256x192 | 0.535 | 0.505 |
| cup (111 photos, 136 boxes) | COCO only, 7,500 images | 192 px | 0.124 | |
| | 1,000 synthetic + COCO | 192 px | 0.187 | 0.180 (seed 0) |
| | 2,000 synthetic + COCO | 256 px | 0.295 | 0.316 |
| | 2,000 synthetic + COCO | 320x256 | 0.381 | 0.406 |
| person (118 photos, 83 boxes) | COCO only, 7,500 images | 192 px | 0.512 | |
| | 1,000 synthetic | 192 px | 0.556 | |
| | 1,000 synthetic + COCO | 192 px | 0.590 | 0.581 |
| | 1,000 synthetic + COCO | 256x192 | 0.707 | 0.643 |
| | 2,000 synthetic, two generators, + COCO | 256x192 | 0.700 | 0.708 |

"Synthetic" means far-object scene prompts through Qwen Image 2.1 Turbo (and Z-Image Turbo
where two generators are named), tone-matched and labeled by OWLv2 at threshold 0.3 (0.2 for
person, whose boxes the teacher scores lower). Without quantization-aware training, plain int8
export loses 0.12-0.33 AP on backpack depending on the seed and erases cups (0.0001), so every
deployed model goes through QAT.

Read these as development numbers: the data mixes, input shapes and detect thresholds were
chosen on these same sessions. A session from a new place is the test that counts.

On the board (Freenove ESP32-S3 N16R8, arduino-esp32 3.3.12), the live detector sketch
running from the camera takes per frame (2026-12-01):

| Model | Inference | Whole frame, capture to boxes | PSRAM free |
|---|---|---|---|
| backpack, 256x192 | 0.63 s | 1.34 s | 5.05 MB |
| person, 256x192 | 0.65 s | 1.35 s | 4.56 MB |
| cup, 320x256 | 1.07 s | 1.82 s | 4.00 MB |
| backpack, 192x192 | 0.47 s | 1.14 s | 4.67 MB |

JPEG decode (0.44 s) and resizing (0.23-0.30 s) make up the rest of each frame. Inference
follows the pixel count, at 6.6-6.8 ms per million MACs in the live sketch.

The board computes what the PC simulation predicts. Replaying the 227 held-out backpack
photos from the SD card through the board gives AP@0.5 0.480, and the PC's copy of the same
path (the board's JPEG decoder, resize and int8 graph) gives identical detections on 225
photos and the same 0.480; the other two differ only in which of several tied lowest-score
boxes is kept. The 0.494 in the table above is the same model fed by Pillow's JPEG decoder
on the PC, so about 0.014 of it does not survive the board's decoder.

What moved the number, in order of size: matching the camera's object scale in the prompt
(small, far-away objects), the student's input resolution (the largest lever for cup and
person), a teacher threshold that fits the prompt, tone matching, and more images. A 4:3
input wastes none of the 4:3 camera frame on padding: 256x192 gives the accuracy of a
256x256 model or better at three quarters of its compute. What did not help or hurt:
simulating the lens distortion, a camera-style LoRA (its gain was leakage from test photos),
training on the camera photos themselves, a ReLU backbone, longer training, Z-Image cups.
`CLAUDE.md` keeps the dated record of every experiment with its config and summary file.

## Setup

PyTorch is installed separately so the CUDA build matches the machine. On Pascal GPUs
(e.g. GTX 1080 Ti, sm_61) use the cu126 wheels; the cu128+ builds dropped Pascal.

```bash
python3 -m venv ~/.venvs/tinyseek && source ~/.venvs/tinyseek/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[generate,label,eval,export,dev]"
pytest
```

Image generation talks to a running ComfyUI server (`server:` in
`configs/generate_comfy.yaml`, or `TINYSEEK_COMFY_URL`) that has the models of the workflow in
`configs/comfy/` installed. Qwen Image 2.1 Turbo is under a research / non-commercial licence;
`configs/comfy/z_image_turbo.json` is an Apache-2.0 alternative.

## Build a detector

All paths are relative to the repo root; `data/` and `runs/` are gitignored. The example is
backpack. Each step resumes if interrupted.

```bash
# 1. Generate 1,000 scenes (about 26 s per 768x576 image on a 1080 Ti)
python -m tinyseek.generate.comfy --config configs/generate_comfy_far.yaml --print-prompts 3   # preview
python -m tinyseek.generate.comfy --config configs/generate_comfy_far.yaml num_images=1000

# 2. Teacher labels: one raw pass, written with filtered copies at several thresholds
python -m tinyseek.label.teacher --teacher owlv2 --prompt backpack \
    --images data/synthetic/backpack/qwen21_turbo_far_v1 \
    --out data/labels/owlv2/synth_qwen21_turbo_far_v1_backpack_raw.json

# 3. Tone-match to the camera (boxes are carried over unchanged)
python -m tinyseek.generate.camsim --preset only_tone \
    --src data/synthetic/backpack/qwen21_turbo_far_v1 \
    --labels data/labels/owlv2/synth_qwen21_turbo_far_v1_backpack_t0.3.json \
    --out data/synthetic/backpack/qwen21_turbo_far_v1_only_tone \
    --out-labels data/labels/owlv2/synth_qwen21_turbo_far_v1_only_tone_backpack_t0.3.json

# 4. Train the student (about 15 min per seed), scored on the held-out camera sessions
python -m tinyseek.train.budget --config configs/base.yaml          # does it fit the ESP32-S3?
python -m tinyseek.train.sweep --conditions heldout_013_014 --prompts backpack --seeds 0 1 2 -- \
    condition=my_backpack synth_set=qwen21_turbo_far_v1_only_tone 'label_variant=""'

# 5. Quantization-aware training and int8 export (CPU, about 20 min), then a detect threshold
scripts/qat_run.sh runs/backpack/my_backpack/seed0 runs/backpack/my_backpack_qat/seed0
python -m tinyseek.eval.threshold --run runs/backpack/my_backpack_qat/seed0 --write-meta

# 6. SD card for the board
python -m tinyseek.deploy.detector_card --model runs/backpack/my_backpack_qat/seed0 \
    --out runs/deploy/detector_card
```

Then build `firmware/detector` in the Arduino IDE and copy the card folder over:
[`firmware/detector/README.md`](firmware/detector/README.md) has the IDE settings, the card
layout, the serial commands and the web page. Several prompts can sit on one card; the board
switches between them at run time.

To train at another input size, add `model.input_size=256` or, for the camera's 4:3
frame, `'model.input_size=[256,192]'` to step 4 (see "Input size" below); the later steps
pick it up from the run.

Each run writes `runs/<prompt>/<condition>/seed<seed>/` with the resolved `config.yaml`
(including the git revision), `train_log.jsonl`, `last.pt` and `eval.json`; an export adds
`model.espdl`, `model_meta.json` and `export.json` (float and int8 AP on the same photos).
The reported model is always the final epoch.

A new prompt needs an entry in `configs/prompts.yaml` and an `objects:` block in a generation
config (the subjects and placements to sample); `configs/generate_comfy_cup.yaml` and
`configs/generate_comfy_person.yaml` are examples. Check object size before generating a full
set: the wide lens makes things small, and the size of the object in the synthetic frame was
the largest single effect measured.

Mixing data: `configs/heldout_013_014_synth2.yaml` trains on two synthetic sets, and the
`*_synth_real.yaml` configs add the prompt's COCO subset (`python -m tinyseek.data.coco
--prompts person cup backpack` downloads it, about 4 GB). COCO helped cup and did nothing
for backpack.

## Measuring honestly

- Test photos come from the board's camera (`firmware/capture` saves them to SD), are culled
  with `tinyseek.data.esp32_prep`, draft-labeled by the teacher and corrected by hand.
- Whole capture sessions are held out per prompt (`tinyseek.data.split_sessions`): backpack
  013/014, cup 016/017, person 006/011. Nothing that trains a generator, adapter or detector
  may see those sessions. Detectors trained on images from a camera-style LoRA scored 0.236
  when the LoRA had seen the test photos and 0.043 when it had not.
- Always check `export.json` before deploying: the int8 number is the one the board computes.
- `tinyseek.deploy.replay` and the detector sketch's replay mode score the board's own output
  on the same photos.

## Repository layout

```
configs/            base.yaml, one config per training condition, generation configs, comfy/ workflows
tinyseek/
  data/             COCO subsets, COCO-format dataset, augmentation, camera-photo culling, session splits
  generate/         comfy.py (generation through ComfyUI), camsim.py (camera simulation),
                    sample.py / train_lora.py / stylize.py (Stable Diffusion 1.5 + LoRA, earlier experiments)
  label/            teacher labeling (OWLv2, Grounding DINO), threshold filtering, review merge
  train/            student model, loss, training, sweep, budget check, QAT, ESP-DL export
  eval/             AP@0.5 (also by object size), ECE, summaries, detect threshold
  deploy/           bit-exact reference of the board's preprocessing and decoding, SD-card staging,
                    board/PC comparison, Arduino sketch generation
firmware/
  capture/          interval photo capture to SD (data collection)
  perf_eval/        ESP-IDF timing and parity test; perf_eval_arduino/ is the same as a sketch
  detector/         the live detector sketch
scripts/            experiment chains (generate -> label -> train -> summarize), qat_run.sh, slurm/
tests/              pytest unit tests, including host builds of the firmware's portable C++
```

On a SLURM cluster any step runs through `scripts/slurm/run.sbatch`:

```bash
sbatch -A <PROJECT_ACCOUNT> scripts/slurm/run.sbatch tinyseek.train.train --config configs/synth_only.yaml prompt=cup
```

## Student

CenterNet-style single-stride detector: a MobileNetV2-0.5 backbone (ImageNet-pretrained;
0.5 is the narrowest pretrained width in timm) with light top-down fusion of the stride
8/16/32 features into one 24x24 head at 192x192 input. It outputs a per-class heatmap plus box
size and center offset, so on-device post-processing is a 3x3 local-maximum test and a few
`expf` calls; no anchors or NMS. Default config: 0.50M parameters (~475 KB int8), ~1.3 MB
peak activations, 71M MACs (`tinyseek.train.budget`). `model.input_size=128` gives the
earlier 128x128 model (31M MACs, 198 ms on the board).

### Input size

`model.input_size` is an int for a square input, or `[width, height]` for a rectangular
one. On the command line: `'model.input_size=[256,192]'` (quoted, because the brackets are
glob characters in a shell). Each side must be a multiple of 32, which is what the fusion of
the stride-8/16/32 features needs; a config with any other size is rejected when it is
loaded.

The frame is always letterboxed the same way: scaled by `min(width / frame width, height /
frame height)`, centred, padded with 114. The camera frame is 800x600, so a square input
spends a quarter of its pixels on padding (192x192 holds a 192x144 picture), while a 4:3
input such as 256x192 has none. Cost follows the pixel count:

| Input (width x height) | Picture of an 800x600 frame | MACs | Peak activations (estimate) | Budget check |
|---|---|---|---|---|
| 192 (192x192) | 192x144 | 71 M | 1.33 MB | fits |
| 256 (256x256) | 256x192 | 125 M | 2.36 MB | fits |
| [256, 192] | 256x192 | 94 M | 1.77 MB | fits |
| [288, 224] | 288x216 | 123 M | 2.32 MB | fits |
| [320, 256] | 320x240 | 157 M | 2.95 MB | fits (the limit is 158 M) |
| 320 (320x320) | 320x240 | 196 M | 3.69 MB | does not fit |

These are `tinyseek.train.budget` estimates. Timed on the board so far: 128x128, 192x192,
256x192 and 320x256 (see the results section); 320x256 comes to 1.07 s of inference, a
little over the one second the MAC limit was meant to stand for. The shapes in use are
256x192 for backpack and person and 320x256 for cup, which needs the resolution most.

Every tool reads the size from the run's `config.yaml`, so training, QAT, export, staging
and the firmware need no other switch. An export records a square input as `input_size` in
`model_meta.json` and in the SD-card sidecar, as before, and a rectangular one as
`input_width` and `input_height`. The firmware takes the shape from the model file itself
([1, height, width, 3]) and accepts sidecars of either form.

## Data and secrets

Nothing under `data/` or `runs/` is committed; everything is regenerated by the commands
above. Camera photos stay off the repository. Wi-Fi credentials for the detector live only
in `config.txt` on the SD card.
