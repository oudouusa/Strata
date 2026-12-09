#!/bin/bash
# 12/05 T=3 の写し（strata-loopT3）: (1) T=2 の新旧ビルドが温度 0 で一字一句同じか、(2) T=3 の selftest と smoke、(3) 難問 8 問を T=2・T=3（温度 0・上限 48000）。
# 本番 8080 は止めて最後に必ず戻す。 video_preempt.sh run -- bash run.sh
W=$HOME/ai-bench/strata-loopT3/t3work; E=$HOME/ai-bench/looped-qwen/eval; TR=$HOME/ai-bench/qwen4-35b/q4loop-trial.sh
N=$HOME/ai-bench/strata-loopT3/terminal; O=$HOME/ai-bench/strata-looped-v0225/terminal
trap 'lsof -tnP -iTCP:8080 -sTCP:LISTEN >/dev/null || { launchctl kickstart gui/501/com.oudouusa.strata-sc117; echo "本番 8080 を戻した $(date +%T)"; }' EXIT
run() { local cfg=$1 tag=$2; shift 2; echo "== $tag $(date +%T)"; CFG=$cfg TAG=t3-$tag NO_RESTORE=1 bash $TR "$@"; }
run $O/strata-sc117-iq3_s-loop-8081.json old-T2 python3 -I $W/same.py $W/same-old-T2.json
run $N/strata-sc117-iq3_s-loopT2-8081.json new-T2 python3 -I $W/same.py $W/same-new-T2.json
python3 -I -c "
import json; a=json.load(open('$W/same-old-T2.json')); b=json.load(open('$W/same-new-T2.json'))
print('T=2 新旧:', ['同じ' if x==y else '違う' for x,y in zip(a,b)])"
STRATA_LOOP_SELFTEST=1 run $N/strata-sc117-iq3_s-loopT3-8081.json T3-smoke python3 -I $W/same.py $W/same-T3.json
grep -h "strata loop" $N/strata-sc117-iq3_s-8081-loop-T3.log | grep -v "^$" | tail -12
for T in 2 3; do
  run $N/strata-sc117-iq3_s-loopT$T-8081.json hard8-T$T bash -c "cd $E && python3 -I lcb_eval.py --tag hard8-t3w-T$T --ids \$(cat hard8.txt) --max-tokens 48000 --temp 0"
done
echo "== done $(date +%T)"
