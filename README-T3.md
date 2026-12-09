# Looped Qwen3.8-Flash-Next を T=3 に（12/05、写し、本番は未変更）
利用者「T=3を写しで作って難問8問で比べて」。strata-looped-v0225（本番のエンジンの源、781d7d55a＋looped-v0.2.25）を worktree で写し、loop.inc・window.cpp・prompt_chain.inc を T=2..8 に。
- 直し: 回ごとの係数（core の LoRA の B・入口の gs/gm・混ぜの γ/dκ を p_idx=p−1・rem_idx=T−1−p で畳む、lp_core_ は (p−1)·16+i）、lp_select(p) で回の係数を差し替え、
  回ごとの GDN/QSA の記憶（lp_ngdn_p_・lp_nq_p_、合計 _x_ を (T−1) 倍、lp_gi/lp_qi・fold・状態の確保）、層の回し方 3 か所（生成の速い道・遅い道・prompt chain）を回の数だけ。
  t_max が null なら回の番号の上限なし（作者の _effective_max_slot と同じ。T=2 には効かない）。
- 設定 terminal/strata-sc117-iq3_s-loopT{2,3}-8081.json（本番とはパスと STRATA_LOOP_PASSES だけ違う）。台本 t3work/run.sh（新旧 T=2 の一致→T=3 selftest＋smoke→難問 8 問）・speed.sh。
## 結果
- 新旧ビルドの T=2 は温度 0 で 3 題とも一字一句同じ。T=3 は selftest 合格（相対 1e-7）、ログ `T=3 … +24 GDN / +8 QSA`、会話の記憶 QSA 20・GDN 60、391・3776・コードとも正しい。GPU +1.2GB。
- 難問 8 問（looped-qwen/eval hard8、温度 0・上限 48000、runs/hard8-t3w-T{2,3}.jsonl）:
| | 正答 | 出力トークン | 時間 | 考える上限（約 3.6 万）に届いた問い |
|---|---|---|---|---|
| 素（12/02、旧エンジン） | 8/8 | 262,591 | 1,757 秒 | 7 |
| T=2（新ビルド） | 8/8 | 148,877 | 1,464 秒 | 0 |
| T=3 | 8/8 | 180,380（T=2 比 +21%） | 2,568 秒（別のセッションの ComfyUI と重なった、静かなら約 2,280 秒の見込み） | 2（104・140） |
  問いごと: T=3 が短いのは 17 だけ（9,192 対 27,843）、94 は同じ、ほかの 6 問は T=3 が長い。
- 静かなときの速さ（speed.sh、難問 6 番を 4000 トークンまで 2 回）: T=2 109〜117 tok/s、T=3 90〜93 tok/s（−19%）。
→ この adapter（alesha v3 ckpt_final）では T=3 は T=2 より考える量も時間も増える。本番は T=2 のまま。試すなら混ぜた adapter（作者が T=3 用の書き出しを出している）を T=3 で。
