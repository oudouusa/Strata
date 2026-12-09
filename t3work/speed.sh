#!/bin/bash
# 12/05 T=2・T=3 の生成の速さを静かなときに測り直す（難問の比べの最中に別の GPU の仕事が重なったため）。本番は止めて最後に戻す
W=$HOME/ai-bench/strata-loopT3/t3work; TR=$HOME/ai-bench/qwen4-35b/q4loop-trial.sh; N=$HOME/ai-bench/strata-loopT3/terminal
trap 'lsof -tnP -iTCP:8080 -sTCP:LISTEN >/dev/null || { launchctl kickstart gui/501/com.oudouusa.strata-sc117; echo "本番 8080 を戻した $(date +%T)"; }' EXIT
for T in 2 3; do echo "== speed T$T $(date +%T)"; CFG=$N/strata-sc117-iq3_s-loopT$T-8081.json TAG=t3-speed-T$T NO_RESTORE=1 bash $TR python3 -I $W/speed.py T$T; done
echo "== done $(date +%T)"
