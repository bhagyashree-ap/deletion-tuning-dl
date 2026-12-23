# shellcheck shell=bash disable=SC2034  # sourced by lib.sh: RUNS, CHAIN1, MODE, ARGS, NEEDS and BUDGET are read there
# The runs, one global priority list (DESIGN.md section 9, docs/plan.md "Runs"). Every chain walks it and skips what
# has finished. spec <run> sets
#   MODE    run.sh's mode: smoke (python -m dmask.smoke), train (dmask.train) or eval (dmask.evaluate)
#   ARGS    the module's arguments after --out <run folder>
#   NEEDS   a run that must have finished first (empty for none)
#   BUDGET  the minutes a chain must have left to start the run (guesses until the smoke run measures speed); the
#           run's timeout is 1.5 x BUDGET (chain.sbatch)
# Defaults not listed: split_seed 0, init paper, noise_std 0.01, eval_variants plain,null, save_mask_steps 100,200,300.
# Only dt-n0d0 keeps the step masks (e-dt-steps and the learning curves read them): every other DT run passes
# --save_mask_steps '' (none). The last six DT runs (initialisation variants) also run on Kaggle's T4s, so they come
# last here.

RUNS=(smoke e-base e-authors dt-n0d0 fft-lr3e-6-d0 dt-shufq dt-n1d0 e-authors-parts e-authors-transfer fft-lr1e-5-d0
      dt-n0d0-rep e-dt-steps dt-n0d1 fft-lr3e-6-d1 fft-lr3e-6-d2 fft-shufq dt-n2d2 dt-nonoise dt-randpos dt-sigma0.005
      dt-sigma0.02 dt-keepall dt-sharp1000)
CHAIN1=(smoke e-base e-authors dt-n0d0 fft-lr3e-6-d0)  # chain 1 (the same time limit as chains 2 and 3), then an export

spec() {  # spec <run>
    local authors=$DL3_DATA/authors_masks=authors steps=$DL3_RUNS/dt-n0d0/masks_step
    MODE=train; NEEDS=smoke; ARGS=()
    case $1 in
        smoke)              MODE=smoke; NEEDS=""; BUDGET=30 ;;
        e-base)             MODE='eval'; BUDGET=35; ARGS=(--what base --variants "plain,null,bos,bos_null") ;;
        e-authors)          MODE='eval'; BUDGET=35; ARGS=(--what masks --mask_root "$authors" --pairs own
                                                        --variants "plain,null,bos,bos_null") ;;
        dt-n0d0)            BUDGET=60; ARGS=(--method dt --noise_seed 0 --data_seed 0 --save_mask_steps "100,200,300"
                                             --eval_variants "plain,null,bos,bos_null") ;;
        fft-lr3e-6-d0)      BUDGET=80
                            ARGS=(--method fft --lr 3e-6 --data_seed 0 --eval_variants "plain,null,bos,bos_null") ;;
        dt-shufq)           BUDGET=50; ARGS=(--method dt --shuffle_questions --save_mask_steps '') ;;
        dt-n1d0)            BUDGET=50; ARGS=(--method dt --noise_seed 1 --data_seed 0 --save_mask_steps '') ;;
        e-authors-parts)    MODE='eval'; BUDGET=60; ARGS=(--what masks --mask_root "$authors" --pairs own
                                                        --transforms "core_only,tail_only,half,random_count"
                                                        --variants plain) ;;
        e-authors-transfer) MODE='eval'; BUDGET=120
                            ARGS=(--what masks --mask_root "$authors" --pairs all --variants plain) ;;
        fft-lr1e-5-d0)      BUDGET=70; ARGS=(--method fft --lr 1e-5 --data_seed 0) ;;
        dt-n0d0-rep)        BUDGET=50; ARGS=(--method dt --noise_seed 0 --data_seed 0 --save_mask_steps '') ;;
        e-dt-steps)         MODE='eval'; NEEDS=dt-n0d0; BUDGET=45
                            ARGS=(--what masks --mask_root "${steps}100=step100" --mask_root "${steps}200=step200"
                                  --mask_root "${steps}300=step300" --pairs own --variants plain) ;;
        dt-n0d1)            BUDGET=50; ARGS=(--method dt --noise_seed 0 --data_seed 1 --save_mask_steps '') ;;
        fft-lr3e-6-d1)      BUDGET=70; ARGS=(--method fft --lr 3e-6 --data_seed 1) ;;
        fft-lr3e-6-d2)      BUDGET=70; ARGS=(--method fft --lr 3e-6 --data_seed 2) ;;
        fft-shufq)          BUDGET=70; ARGS=(--method fft --lr 3e-6 --shuffle_questions) ;;
        dt-n2d2)            BUDGET=50; ARGS=(--method dt --noise_seed 2 --data_seed 2 --save_mask_steps '') ;;
        dt-nonoise)         BUDGET=50; ARGS=(--method dt --init wanda_nonoise --save_mask_steps '') ;;
        dt-randpos)         BUDGET=50; ARGS=(--method dt --init random_pos --save_mask_steps '') ;;
        dt-sigma0.005)      BUDGET=50; ARGS=(--method dt --noise_std 0.005 --save_mask_steps '') ;;
        dt-sigma0.02)       BUDGET=50; ARGS=(--method dt --noise_std 0.02 --save_mask_steps '') ;;
        dt-keepall)         BUDGET=50; ARGS=(--method dt --init keep_all --save_mask_steps '') ;;
        dt-sharp1000)       BUDGET=50
                            ARGS=(--method dt --sharpness_start 1000 --sharpness_end 1000 --save_mask_steps '') ;;
        *) die "scripts/hpc/runs.sh has no run named '$1'" ;;
    esac
}
