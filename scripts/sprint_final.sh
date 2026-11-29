#!/usr/bin/env bash
# Sprint final round (2026-11-29): each prompt at its adopted input shape with the Z-Image set
# added, to compare with the same shape without it (scripts/sprint_rect.sh):
#   backpack  256x192  far_v1 + far_v2 + zimage_turbo_far_v1          (without: 0.535 on 013/014)
#   cup       320x256  cup_v1 + cup_v2 + zimage_turbo_cup_v1 + COCO   (without: 0.381 on 016/017)
#   person    256x192  person_v1 + zimage_turbo_person_v1 + COCO, teacher 0.2  (without: 0.707 on 006+011)
# 3 seeds each. Each prompt's training is followed by QAT + int8 export on the CPU
# (scripts/qat_run.sh), started in the background so the GPU moves on to the next prompt.
# The person step waits for scripts/sprint_night3.sh to finish the Z-Image person set.
set -uo pipefail
cd /home/thelumine/Projects/tinyseek/.claude/worktrees/scaffold
PY="${PYTHON:-/home/thelumine/.venvs/tinyseek/bin/python}"
SEEDS="${SEEDS:-0 1 2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"  # up to five QAT runs share the CPU

sweep() {  # sweep <prompt> <config> <condition> <overrides...>
    local prompt="$1" config="$2" condition="$3"
    shift 3
    "$PY" -m tinyseek.train.sweep --conditions "$config" --prompts "$prompt" --seeds $SEEDS -- \
        "condition=${condition}" 'label_variant=""' "$@"
}
qat_seed() {  # qat_seed <prompt> <condition> <seed>
    [ -f "runs/$1/qat_${2#heldout_}/seed$3/export.json" ] ||
        avm run "tinyseek qat $1 ${2#heldout_} seed$3 (cpu)" -- \
            bash scripts/qat_run.sh "runs/$1/$2/seed$3" "runs/$1/qat_${2#heldout_}/seed$3"
}
qat() {  # qat <prompt> <condition> [parallel] : QAT + export of every seed, in turn or all at once
    local seed
    for seed in $SEEDS; do
        if [ "${3:-}" = parallel ]; then qat_seed "$1" "$2" "$seed" & else qat_seed "$1" "$2" "$seed"; fi
    done
    wait
}

BP=heldout_far_v1_v2_zimage_tone_256x192
sweep backpack heldout_013_014_synth3 "$BP" synth_set=qwen21_turbo_far_v1_only_tone \
    synth_set_b=qwen21_turbo_far_v2_only_tone synth_set_c=zimage_turbo_far_v1_only_tone 'model.input_size=[256,192]'
qat backpack "$BP" &

CUP=heldout_cup_v1_v2_zimage_tone_plus_real_320x256
sweep cup heldout_cup_016_017_synth3_real "$CUP" synth_set=qwen21_turbo_cup_v1_only_tone \
    synth_set_b=qwen21_turbo_cup_v2_only_tone synth_set_c=zimage_turbo_cup_v1_only_tone 'model.input_size=[320,256]'
qat cup "$CUP" parallel &  # about 4 h per seed at 320x256 with COCO, so the seeds run side by side

PERSON_LABELS=data/labels/owlv2/synth_zimage_turbo_person_v1_only_tone_person_t0.2.json
until [ -f "$PERSON_LABELS" ]; do sleep 60; done
PERSON=heldout_person_v1_zimage_tone_plus_real_t0.2_256x192
sweep person heldout_person_006_011_synth2_real "$PERSON" synth_set=qwen21_turbo_person_v1_only_tone \
    synth_set_b=zimage_turbo_person_v1_only_tone teacher_threshold=0.2 'model.input_size=[256,192]'
qat person "$PERSON" &
wait
