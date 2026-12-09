// metal/src/engine/loop.inc - the Looped Qwen3.8-Flash-Next adapter (alesha-pro/Looped-Qwen3.8-Flash-Next, MIT) in the
// Metal decode window.  Included by window.cpp (Window's members).  12/02 local port; the math follows the reference
// vllm_looped_qwen38/layers.py + modeling_looped_qwen4_exp.py (mode gated_workspace, T = 2, LoopCD off).
//
// STRATA_LOOP_ADAPTER=<ckpt_final.safetensors>  (reads <same stem>.json beside it)   STRATA_LOOP_PASSES=2 (1 = off)
// STRATA_LOOP_SELFTEST=1: the kernels against the CPU at load.
//
// The GGUF stores the GDN value heads in llama.cpp's tiled order (convert: _reorder_v_heads; gdn.metal: "value head h
// reads q/k head h % h_k"), the checkpoint in HF's grouped order: the B rows of in_proj_qkv (its V part), in_proj_z,
// in_proj_a, in_proj_b and the A columns of out_proj are permuted here at load.

namespace lpj {   // a minimal JSON reader (safetensors header, the sidecar)
struct V {
    enum K { Null, Num, Str, Arr, Obj, Bool } k = Null;
    double n = 0; std::string s; std::vector<V> a; std::vector<std::pair<std::string, V>> o;
    const V* get(const std::string& key) const { for (auto& p : o) if (p.first == key) return &p.second; return nullptr; }
};
struct P {
    const char* c; const char* e;
    void ws() { while (c < e && (*c == ' ' || *c == '\n' || *c == '\r' || *c == '\t')) ++c; }
    bool str(std::string& out) {
        if (c >= e || *c != '"') return false;
        ++c;
        while (c < e && *c != '"') {
            if (*c == '\\' && c + 1 < e) { ++c; out += *c == 'n' ? '\n' : *c; ++c; continue; }
            out += *c++;
        }
        if (c >= e) return false;
        ++c;
        return true;
    }
    bool val(V& v) {
        ws();
        if (c >= e) return false;
        if (*c == '{') {
            v.k = V::Obj; ++c; ws();
            if (c < e && *c == '}') { ++c; return true; }
            for (;;) {
                ws(); std::string key; if (!str(key)) return false; ws();
                if (c >= e || *c != ':') return false;
                ++c; V x; if (!val(x)) return false;
                v.o.emplace_back(std::move(key), std::move(x)); ws();
                if (c < e && *c == ',') { ++c; continue; }
                if (c < e && *c == '}') { ++c; return true; }
                return false;
            }
        }
        if (*c == '[') {
            v.k = V::Arr; ++c; ws();
            if (c < e && *c == ']') { ++c; return true; }
            for (;;) {
                V x; if (!val(x)) return false;
                v.a.push_back(std::move(x)); ws();
                if (c < e && *c == ',') { ++c; continue; }
                if (c < e && *c == ']') { ++c; return true; }
                return false;
            }
        }
        if (*c == '"') { v.k = V::Str; return str(v.s); }
        if (e - c >= 4 && std::strncmp(c, "null", 4) == 0) { v.k = V::Null; c += 4; return true; }
        if (e - c >= 4 && std::strncmp(c, "true", 4) == 0) { v.k = V::Bool; v.n = 1; c += 4; return true; }
        if (e - c >= 5 && std::strncmp(c, "false", 5) == 0) { v.k = V::Bool; v.n = 0; c += 5; return true; }
        char* end = nullptr;
        v.n = std::strtod(c, &end);
        if (end == c) return false;
        v.k = V::Num; c = end;
        return true;
    }
};
inline bool parse(const std::string& text, V& out) { P p{text.data(), text.data() + text.size()}; return p.val(out); }
}  // namespace lpj

namespace {
enum LpTgt { LT_QKV, LT_Z, LT_A, LT_B, LT_OUT, LT_Q, LT_K, LT_V, LT_O, LT_GATE, LT_SHG, LT_SHU, LT_SHD, LT_N };
const char* lp_suffix(int t) {
    static const char* s[LT_N] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                                  "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                  "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"};
    return s[t];
}
struct LpHost { std::vector<int64_t> shape; std::vector<float> d; };
}  // namespace

bool Window::lp_load(std::string& err) {
    const char* path = std::getenv("STRATA_LOOP_ADAPTER");
    if (!path || !*path) return true;
    lp_T_ = std::getenv("STRATA_LOOP_PASSES") ? std::atoi(std::getenv("STRATA_LOOP_PASSES")) : 2;
    if (lp_T_ <= 1) { std::fprintf(stderr, "strata loop: STRATA_LOOP_PASSES=%d: the stock forward\n", lp_T_); return true; }
    if (lp_T_ != 2) { err = "strata loop: only STRATA_LOOP_PASSES=2 in this port"; return false; }
    if (stream_) { err = "strata loop: not with SSD expert streaming (the extra pass revisits the core's experts)"; return false; }
    if (g_slot_cap > 0) { err = "strata loop: not with --batch slots"; return false; }
    // ---- the sidecar
    float alpha = 32.0f; int t_max = 3; std::string mode = "gated_workspace";
    {
        std::string js = path;
        const size_t dot = js.rfind(".safetensors");
        if (dot != std::string::npos) js = js.substr(0, dot) + ".json";
        std::ifstream f(js);
        if (f) {
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            lpj::V root;
            if (!lpj::parse(text, root)) { err = "strata loop: cannot parse " + js; return false; }
            if (const lpj::V* lc = root.get("loop_config")) {
                if (auto* v = lc->get("core_start")) lp_cs_ = (int) v->n;
                if (auto* v = lc->get("core_end")) lp_ce_ = (int) v->n;
                if (auto* v = lc->get("coda_lora_layers")) lp_ncoda_ = (int) v->n;
                if (auto* v = lc->get("lora_alpha")) alpha = (float) v->n;
                if (auto* v = lc->get("mode")) mode = v->s;
                if (auto* v = lc->get("t_max")) if (v->k == lpj::V::Num) t_max = (int) v->n;
                if (auto* v = lc->get("loop_cd_omega")) if (v->n != 0.0) std::fprintf(stderr, "strata loop: loop_cd_omega %g in the sidecar: not applied (0)\n", v->n);
                if (auto* v = lc->get("delta_rms_match")) if (v->k == lpj::V::Bool && v->n != 0) lp_drm_ = true;
                if (auto* v = lc->get("per_pass_conditioning")) if (v->k == lpj::V::Bool && v->n == 0) { err = "strata loop: per_pass_conditioning false is not supported"; return false; }
            }
        }
    }
    if (const char* e = std::getenv("STRATA_LOOP_DRM")) lp_drm_ = std::atoi(e) != 0;   // diagnosis: force delta_rms_match on / off
    if (mode != "gated_workspace") { err = "strata loop: mode " + mode + " is not supported (gated_workspace only)"; return false; }
    if (lp_cs_ % G_QI != 0 || lp_ce_ <= lp_cs_ || lp_ce_ > G_NL || lp_ce_ + lp_ncoda_ > G_NL) { err = "strata loop: core range"; return false; }
    // ---- the safetensors
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = std::string("strata loop: cannot open ") + path; return false; }
    uint64_t hn = 0;
    f.read((char*) &hn, 8);
    if (!f || hn > (1u << 26)) { err = "strata loop: bad safetensors header"; return false; }
    std::string head(hn, '\0');
    f.read(head.data(), (std::streamsize) hn);
    lpj::V root;
    if (!f || !lpj::parse(head, root) || root.k != lpj::V::Obj) { err = "strata loop: bad safetensors header"; return false; }
    std::map<std::string, LpHost> ts;
    const uint64_t base = 8 + hn;
    for (const auto& [name, v] : root.o) {
        if (name == "__metadata__") continue;
        const lpj::V *dt = v.get("dtype"), *sh = v.get("shape"), *off = v.get("data_offsets");
        if (!dt || !sh || !off || dt->s != "F32" || off->a.size() != 2) { err = "strata loop: tensor " + name + " is not F32"; return false; }
        LpHost h;
        size_t n = 1;
        for (auto& x : sh->a) { h.shape.push_back((int64_t) x.n); n *= (size_t) x.n; }
        const uint64_t s0 = (uint64_t) off->a[0].n, s1 = (uint64_t) off->a[1].n;
        if (s1 - s0 != n * 4) { err = "strata loop: tensor " + name + " size"; return false; }
        h.d.resize(n);
        f.seekg((std::streamoff) (base + s0));
        f.read((char*) h.d.data(), (std::streamsize) (n * 4));
        if (!f) { err = "strata loop: short read in " + name; return false; }
        ts.emplace(name, std::move(h));
    }
    auto get = [&](const std::string& k) -> const LpHost* { auto it = ts.find(k); return it == ts.end() ? nullptr : &it->second; };
    auto up = [&](const std::vector<float>& v) { mtl::Buffer b = cx_->alloc(v.size() * 4); std::memcpy(b.ptr, v.data(), v.size() * 4); return b; };
    const int max_slot = t_max >= 2 ? std::max(0, t_max - 2) : -1;
    auto clamp_slot = [&](int idx, int ns) { int cap = ns - 1; if (max_slot >= 0) cap = std::min(cap, max_slot); return std::max(0, std::min(idx, cap)); };
    const int p_idx = 0, rem_idx = lp_T_ - 1 - 1;   // the one extra pass p = 1
    // diagnosis switches: STRATA_LOOP_NOPERM=1 (HF row order as is), STRATA_LOOP_OFF=<coda,corelora,entry,mixer> (parts left out)
    const bool noperm = std::getenv("STRATA_LOOP_NOPERM") && std::string(std::getenv("STRATA_LOOP_NOPERM")) == "1";
    const std::string off = std::getenv("STRATA_LOOP_OFF") ? std::getenv("STRATA_LOOP_OFF") : "";
    auto is_off = [&](const char* w) { return off.find(w) != std::string::npos; };
    if (noperm || !off.empty()) std::fprintf(stderr, "strata loop: DIAGNOSIS noperm=%d off=%s\n", (int) noperm, off.c_str());
    // ---- the V-head permutation (GGUF position i holds HF row perm[i]); hd = the head's width (128 for qkv-V / z / out, 1 for a / b)
    auto vperm = [&](int hd) {
        const int nk = G_HK, nvk = G_HV / G_HK, n = G_HV * hd;
        std::vector<int> p((size_t) n);
        // idx = arange(n).reshape(nk, nvk, hd).permute(1, 0, 2).reshape(n): GGUF (j, k, d) <- HF (k, j, d)
        for (int j = 0; j < nvk; ++j)
            for (int k = 0; k < nk; ++k)
                for (int d = 0; d < hd; ++d) p[(size_t) ((j * nk + k) * hd + d)] = (k * nvk + j) * hd + d;
        return p;
    };
    const int vhd = G_ZV / G_HV;   // 128
    // ---- one target: A (rank x in) and the folded B_eff (out x rank), permuted for the GGUF
    struct Pair { std::vector<float> A, B; int in = 0, out = 0, rank = 0; };
    auto fold = [&](const std::string& pfx, int t, bool per_pass, Pair& o) -> bool {
        const LpHost *a = get(pfx + ".lora_a"), *b = get(pfx + ".lora_b");
        if (!a || !b) return false;
        if (std::all_of(b->d.begin(), b->d.end(), [](float v) { return v == 0.0f; })) return false;   // B == 0 (v4 Phase A): no hook
        o.rank = (int) a->shape[0]; o.in = (int) a->shape[1]; o.out = (int) b->shape[0];
        const float scale = alpha > 0 ? alpha / (float) o.rank : 1.0f;
        std::vector<float> gate((size_t) o.rank, 1.0f);
        if (per_pass) {
            const LpHost *pd = get(pfx + ".pass_delta"), *rd = get(pfx + ".rem_delta");
            if (pd && rd) {
                const int pi = clamp_slot(p_idx, (int) pd->shape[0]), ri = clamp_slot(rem_idx, (int) rd->shape[0]);
                for (int r = 0; r < o.rank; ++r) gate[(size_t) r] += pd->d[(size_t) pi * o.rank + r] + rd->d[(size_t) ri * o.rank + r];
            }
        }
        o.A = a->d;
        o.B.resize((size_t) o.out * o.rank);
        // rows of B in the GGUF's order
        std::vector<int> rowp((size_t) o.out);
        for (int i = 0; i < o.out; ++i) rowp[(size_t) i] = i;
        if (noperm) {
        } else if (t == LT_QKV) {
            const auto p = vperm(vhd);
            const int v0 = o.out - G_HV * vhd;
            for (int i = 0; i < G_HV * vhd; ++i) rowp[(size_t) (v0 + i)] = v0 + p[(size_t) i];
        } else if (t == LT_Z) {
            rowp = vperm(vhd);
        } else if (t == LT_A || t == LT_B) {
            rowp = vperm(1);
        }
        for (int i = 0; i < o.out; ++i)
            for (int r = 0; r < o.rank; ++r)
                o.B[(size_t) i * o.rank + r] = b->d[(size_t) rowp[(size_t) i] * o.rank + r] * gate[(size_t) r] * scale;
        if (t == LT_OUT && !noperm) {   // the input columns of out_proj
            const auto p = vperm(vhd);
            std::vector<float> A2(o.A.size());
            for (int r = 0; r < o.rank; ++r)
                for (int c = 0; c < o.in; ++c) A2[(size_t) r * o.in + c] = o.A[(size_t) r * o.in + p[(size_t) c]];
            o.A.swap(A2);
        }
        return true;
    };
    // ---- a layer's hooks: the targets grouped by their input
    auto build_layer = [&](const std::string& pfx, bool per_pass, LpL& L) -> bool {
        Pair pr[LT_N];
        bool have[LT_N] = {};
        for (int t = 0; t < LT_N; ++t) have[t] = fold(pfx + lp_suffix(t), t, per_pass, pr[t]);
        auto group = [&](LpG& g, std::initializer_list<int> tl) -> bool {
            std::vector<float> Acat;
            int in = -1, rt = 0;
            for (int t : tl) {
                if (!have[t]) continue;
                if (in >= 0 && pr[t].in != in) { err = "strata loop: group input widths differ in " + pfx; return false; }
                in = pr[t].in;
                L.t[t].B = up(pr[t].B); L.t[t].out = pr[t].out; L.t[t].rank = pr[t].rank; L.t[t].r0 = rt;
                Acat.insert(Acat.end(), pr[t].A.begin(), pr[t].A.end());
                rt += pr[t].rank;
                g.tg.push_back(t);
            }
            if (rt > 0) { g.A = up(Acat); g.n_in = in; g.rt = rt; }
            return true;
        };
        if (!group(L.gA, {LT_QKV, LT_Z, LT_A, LT_B, LT_Q, LT_K, LT_V}) || !group(L.gO, {LT_OUT, LT_O}) ||
            !group(L.gF, {LT_GATE, LT_SHG, LT_SHU}) || !group(L.gD, {LT_SHD}))
            return false;
        L.on = L.gA.rt + L.gO.rt + L.gF.rt + L.gD.rt > 0;
        return true;
    };
    const int core_len = lp_ce_ - lp_cs_;
    lp_core_.assign((size_t) core_len, LpL());
    for (int i = 0; i < core_len && !is_off("corelora"); ++i)
        if (!build_layer("core_steps." + std::to_string(i) + ".layer.", true, lp_core_[(size_t) i])) return false;
    lp_coda_.assign((size_t) lp_ncoda_, LpL());
    for (int j = 0; j < lp_ncoda_ && !is_off("coda"); ++j)
        if (!build_layer("coda." + std::to_string(j) + ".", false, lp_coda_[(size_t) j])) return false;
    // ---- the workspace entry
    {
        const LpHost *ns = get("workspace_entry.norm_s.weight"), *na = get("workspace_entry.norm_a.weight"),
                     *ea = get("workspace_entry.entry_a"), *eb = get("workspace_entry.entry_b"),
                     *gsb = get("workspace_entry.g_state_base"), *gmb = get("workspace_entry.g_mix_base");
        if (!ns || !na || !ea || !eb || !gsb || !gmb) { err = "strata loop: workspace_entry tensors missing"; return false; }
        if ((int) ea->shape[1] != 2 * G_HCD || (int) eb->shape[0] != G_HCD) { err = "strata loop: workspace_entry shapes"; return false; }
        lp_erank_ = (int) ea->shape[0];
        std::vector<float> gs = gsb->d, gm = gmb->d;
        const LpHost *gsp = get("workspace_entry.g_state_pass"), *gsr = get("workspace_entry.g_state_rem"),
                     *gmp = get("workspace_entry.g_mix_pass"), *gmr = get("workspace_entry.g_mix_rem");
        if (gsp && gsr && gmp && gmr) {
            const int pi = clamp_slot(p_idx, (int) gsp->shape[0]), ri = clamp_slot(rem_idx, (int) gsr->shape[0]);
            for (int j = 0; j < G_HCD; ++j) {
                gs[(size_t) j] += gsp->d[(size_t) pi * G_HCD + j] + gsr->d[(size_t) ri * G_HCD + j];
                gm[(size_t) j] += gmp->d[(size_t) pi * G_HCD + j] + gmr->d[(size_t) ri * G_HCD + j];
            }
        }
        for (float& v : gs) v = std::tanh(v);
        if (lp_drm_) for (float& v : gm) v = std::tanh(v);
        if (is_off("entry")) { std::fill(gs.begin(), gs.end(), 1.0f); std::fill(gm.begin(), gm.end(), 0.0f); }   // R = ns * rms_a (m_prev at the anchor's scale)
        lp_ns_w_ = up(ns->d); lp_na_w_ = up(na->d); lp_ea_ = up(ea->d); lp_eb_ = up(eb->d); lp_gs_ = up(gs); lp_gm_ = up(gm);
    }
    // ---- the mixers (all the steps in one buffer each: step i at i * the step's size)
    std::vector<float> mn_all, ma_all, mb_all, mg_all, mdk_all;
    lp_mhas_.assign((size_t) core_len, 1);
    lp_mrank_ = 0;
    for (int i = 0; i < core_len; ++i)
        if (const LpHost* ma = get("core_steps." + std::to_string(i) + ".mixer.mix_a")) { lp_mrank_ = (int) ma->shape[0]; break; }
    if (lp_mrank_ <= 0) { err = "strata loop: no mixer in the sidecar"; return false; }
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "core_steps." + std::to_string(i) + ".mixer.";
        const LpHost *nw = get(p + "norm.weight"), *ma = get(p + "mix_a"), *mb = get(p + "mix_b"), *g = get(p + "gamma"),
                     *dk = get(p + "delta_kappa");
        if (!g) {   // no mixer at this step (layers.py stages zeros: x + 0 x + 0 d = x); its rows are kept zero and the step skipped
            lp_mhas_[(size_t) i] = 0;
            mn_all.insert(mn_all.end(), (size_t) G_HCD, 1.0f); ma_all.insert(ma_all.end(), (size_t) lp_mrank_ * G_HCD, 0.0f);
            mb_all.insert(mb_all.end(), (size_t) G_HCD * lp_mrank_, 0.0f); mg_all.insert(mg_all.end(), (size_t) G_HCD, 0.0f);
            mdk_all.insert(mdk_all.end(), (size_t) G_HCD, 0.0f);
            continue;
        }
        if (!nw || !ma || !mb || !dk) { err = "strata loop: mixer tensors missing at step " + std::to_string(i); return false; }
        if ((int) ma->shape[0] != lp_mrank_) { err = "strata loop: mixer ranks differ at step " + std::to_string(i); return false; }
        std::vector<float> gv = g->d, dv = dk->d;
        const LpHost *gp = get(p + "gamma_pass"), *gr = get(p + "gamma_rem"), *dp = get(p + "dkappa_pass"), *dr = get(p + "dkappa_rem");
        if (gp && gr && dp && dr) {
            const int pi = clamp_slot(p_idx, (int) gp->shape[0]), ri = clamp_slot(rem_idx, (int) gr->shape[0]);
            for (int j = 0; j < G_HCD; ++j) {
                gv[(size_t) j] += gp->d[(size_t) pi * G_HCD + j] + gr->d[(size_t) ri * G_HCD + j];
                dv[(size_t) j] += dp->d[(size_t) pi * G_HCD + j] + dr->d[(size_t) ri * G_HCD + j];
            }
        }
        if (lp_drm_) { for (float& v : gv) v = std::tanh(v); for (float& v : dv) v = std::tanh(v); }
        if (is_off("mixer")) { std::fill(gv.begin(), gv.end(), 0.0f); std::fill(dv.begin(), dv.end(), 0.0f); }
        if ((int) nw->d.size() != G_HCD || (int) ma->shape[1] != G_HCD || (int) mb->shape[0] != G_HCD || (int) mb->shape[1] != lp_mrank_) {
            err = "strata loop: mixer shapes at step " + std::to_string(i); return false;
        }
        mn_all.insert(mn_all.end(), nw->d.begin(), nw->d.end()); ma_all.insert(ma_all.end(), ma->d.begin(), ma->d.end());
        mb_all.insert(mb_all.end(), mb->d.begin(), mb->d.end()); mg_all.insert(mg_all.end(), gv.begin(), gv.end());
        mdk_all.insert(mdk_all.end(), dv.begin(), dv.end());
    }
    lp_mn_ = up(mn_all); lp_ma_ = up(ma_all); lp_mb_ = up(mb_all); lp_mg_ = up(mg_all); lp_mdk_ = up(mdk_all);
    // ---- scratch
    auto A = [&](size_t bytes) { return cx_->alloc(bytes); };
    lp_anchor_ = A(4 * (size_t) MAXT * G_HCD); lp_mprev_ = A(4 * (size_t) MAXT * G_HCD); lp_cat_ = A(4 * (size_t) MAXT * 2 * G_HCD);
    lp_rms_ = A(4 * (size_t) MAXT * HC); lp_u_ = A(4 * (size_t) MAXT * G_HCD); lp_dummy_ = A(4 * (size_t) MAXT * HC);
    lp_tmpE_ = A(4 * (size_t) MAXT * std::max(lp_erank_, lp_mrank_));
    lp_rsb_ = A(4 * (size_t) MAXT * HC); lp_tmpM_ = A(4 * (size_t) core_len * MAXT * lp_mrank_);
    lp_D_ = A(4 * (size_t) core_len * MAXT * G_HCD);
    lp_De_ = A(4 * (size_t) MAXT * G_HCD); lp_ratio_ = A(4 * (size_t) MAXT * HC);
    for (auto& b : lp_tmp_) b = A(4 * (size_t) MAXT * 128);
    // the extra pass's own GDN / QSA states (slots after the stock ones)
    for (int l = lp_cs_; l < lp_ce_; ++l) (l % G_QI != G_QI - 1 ? lp_ngdn_x_ : lp_nq_x_)++;
    lp_lib_ = cx_->compile({engine_msl_dir() + "/loop.metal"}, "");
    // STRATA_LOOP_DECODE: old = the first port's decode dispatches; a mask of the newer ones (1 the A step beside the GEMVs,
    // 2 lp_a8, 4 the fused applies with the mixers precomputed); default 5.  12/02 STRATA_LOOP_FLIP=100 over ~1500 real decode windows
    // each (mixed widths, M5 Ultra): 1 -2.5%, 4 -1.7%, 2 +3.7% (a threadgroup per rank row is too few threadgroups: kept off)
    if (const char* e = std::getenv("STRATA_LOOP_DECODE")) {
        lp_dec_mask_ = std::string(e) == "old" ? 0 : std::atoi(e);
        std::fprintf(stderr, "strata loop: STRATA_LOOP_DECODE=%s (mask %d)\n", e, lp_dec_mask_);
    }
    lp_dec_on_ = lp_dec_mask_;
    lp_on_ = lp_loaded_ = true;
    size_t hooks = 0;
    for (auto* v : {&lp_core_, &lp_coda_})
        for (auto& L : *v) for (auto& g : {L.gA, L.gO, L.gF, L.gD}) hooks += g.tg.size();
    std::fprintf(stderr, "strata loop: %s: T=%d, core [%d, %d), coda %d, %zu LoRA hooks, entry rank %d, mixer rank %d, "
                         "+%d GDN / +%d QSA states, alpha %g, delta_rms_match %d, mixers %d of %d steps\n",
                 path, lp_T_, lp_cs_, lp_ce_, lp_ncoda_, hooks, lp_erank_, lp_mrank_, lp_ngdn_x_, lp_nq_x_, alpha, (int) lp_drm_,
                 (int) std::count(lp_mhas_.begin(), lp_mhas_.end(), 1), core_len);
    return true;
}

// ---- the dispatches
void Window::lp_group(std::vector<mtl::Dispatch>& ds, const LpL& L, const LpG& g, int gk, const Act& x, int ntok,
                      std::initializer_list<LpOut> outs, bool half_x, bool beside) {
    if (g.rt == 0) return;
    struct LpA { uint32_t n_in, rt, x_stride, r0; } aa{(uint32_t) g.n_in, (uint32_t) g.rt, (uint32_t) x.n, 0u};
    mtl::Dispatch a;
    if (!half_x && ntok <= 8 && (lp_dec_on_ & 2)) {   // a window: each A row read once for all its tokens (lp_a8)
        struct LpA8 { uint32_t n_in, rt, x_stride, r0, ntok; } a8{(uint32_t) g.n_in, (uint32_t) g.rt, (uint32_t) x.n, 0u, (uint32_t) ntok};
        a.p = P(lp_lib_, "lp_a8", {}, "lp_a8");
        a.args = {mtl::Arg::B(g.A), mtl::Arg::B(x.b), mtl::Arg::B(lp_tmp_[gk]), mtl::Arg::V(a8)};
        a.grid[0] = (uint32_t) g.rt;
    } else {
        a.p = half_x ? P(lp_lib_, "lp_a_h", {}, "lp_a_h") : P(lp_lib_, "lp_a", {}, "lp_a");
        a.args = {mtl::Arg::B(g.A), mtl::Arg::B(x.b), mtl::Arg::B(lp_tmp_[gk]), mtl::Arg::V(aa)};
        a.grid[0] = (uint32_t) g.rt;
        a.grid[1] = (uint32_t) ntok;
    }
    a.tg[0] = 256;
    // beside: x was ready for the GEMVs just pushed (they read it too) and lp_tmp_[gk] is this group's own, so the A step
    // joins their barrier group instead of opening one (the decode window; one barrier fewer per hook group)
    if (beside && (lp_dec_on_ & 1)) nb_ = true;
    push(ds, a);
    bool first = true;
    for (const LpOut& o : outs) {
        const LpT& t = L.t[o.tgt];
        if (t.rank == 0) continue;
        struct LpB { uint32_t n_out, rank, rt, r0, y_stride; } ab{(uint32_t) t.out, (uint32_t) t.rank, (uint32_t) g.rt, (uint32_t) t.r0,
                                                                   (uint32_t) o.stride};
        mtl::Dispatch b;
        b.p = P(lp_lib_, "lp_b", {}, "lp_b");
        b.args = {mtl::Arg::B(t.B), mtl::Arg::B(lp_tmp_[gk]), mtl::Arg::B(*o.y, o.off), mtl::Arg::V(ab)};
        b.grid[0] = (uint32_t) ((t.out + 255) / 256);
        b.grid[1] = (uint32_t) ntok;
        b.tg[0] = 256;
        if (!first) nb_ = true;   // the outputs are distinct buffers / ranges
        push(ds, b);
        first = false;
    }
}

const Window::LpL* Window::lp_layer(int l) const {
    if (!lp_on_) return nullptr;
    if (lp_pass_ == 1) return &lp_core_[(size_t) (l - lp_cs_)];
    if (l >= lp_ce_ && l < lp_ce_ + lp_ncoda_) return &lp_coda_[(size_t) (l - lp_ce_)];
    return nullptr;
}

// the GDN / QSA state ordinal of layer l in the current pass
int Window::lp_gi(int l) const {
    if (lp_pass_ == 1) { const int k = l - lp_cs_; return G_NGDN + (k - k / G_QI); }
    return l - l / G_QI;
}
int Window::lp_qi(int l) const {
    if (lp_pass_ == 1) return G_NL / G_QI + (l - lp_cs_) / G_QI;
    return l / G_QI;
}

// the pending HC write of the last sublayer applied to R_ (gr_norm with apply; its xn is scratch)
void Window::lp_materialize(std::vector<mtl::Dispatch>& ds, int ntok) {
    const gguf::Tensor& tn = T("blk.0.hc_attn_norm.weight");
    GrArgs a{N, HC, LR, (uint32_t) ntok, 1u, eps_};
    mtl::Dispatch d;
    d.p = P(lib_, k_norm(), {}, k_norm());
    d.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_), mtl::Arg::V(a)};
    d.grid[0] = HC;
    d.grid[1] = (uint32_t) ntok;
    d.tg[0] = 256;
    push(ds, d);
}

void Window::lp_copy(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, const mtl::Buffer& dst, int ntok) {
    const uint32_t n = (uint32_t) ntok * G_HCD;
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_copy", {}, "lp_copy");
    d.args = {mtl::Arg::B(src), mtl::Arg::B(dst), mtl::Arg::V(n)};
    d.grid[0] = (n + 255) / 256;
    d.tg[0] = 256;
    push(ds, d);
}

namespace { struct LpN { uint32_t n, hc, x_stride, y_stride, y_off; float eps; uint32_t has_w, has_rms; };
            struct LpE { uint32_t hcd, n, hc, rank, drm; };
            struct LpR { uint32_t n, hc, ref_stride, d_stride; }; }

// delta_rms_match: lp_De_ = tmp . B (rows of B from b_off), lp_ratio_ = rms(ref) / rms(lp_De_) per (token, stream)
void Window::lp_dvrr(std::vector<mtl::Dispatch>& ds, int ntok, const mtl::Buffer& tmp, const mtl::Buffer& B, size_t b_off, int rank,
                     const mtl::Buffer& ref) {
    LpE e{(uint32_t) G_HCD, (uint32_t) N, (uint32_t) HC, (uint32_t) rank, 1u};
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_dv", {}, "lp_dv");
    d.args = {mtl::Arg::B(tmp), mtl::Arg::B(B, b_off), mtl::Arg::B(lp_De_), mtl::Arg::V(e)};
    d.grid[0] = (G_HCD + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
    LpR r{(uint32_t) N, (uint32_t) HC, (uint32_t) G_HCD, (uint32_t) G_HCD};
    mtl::Dispatch q;
    q.p = P(lp_lib_, "lp_rr", {}, "lp_rr");
    q.args = {mtl::Arg::B(ref), mtl::Arg::B(lp_De_), mtl::Arg::B(lp_ratio_), mtl::Arg::V(r)};
    q.grid[0] = HC; q.grid[1] = (uint32_t) ntok; q.tg[0] = 256;
    push(ds, q);
}

void Window::lp_gn(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const mtl::Buffer& w, const mtl::Buffer& y, uint32_t y_stride,
                   uint32_t y_off, const mtl::Buffer* rms, int ntok, size_t w_off) {
    LpN a{(uint32_t) N, (uint32_t) HC, (uint32_t) G_HCD, y_stride, y_off, 1e-6f, 1u, rms ? 1u : 0u};
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_gn", {}, "lp_gn");
    d.args = {mtl::Arg::B(x), mtl::Arg::B(w, w_off), mtl::Arg::B(y), mtl::Arg::B(rms ? *rms : lp_dummy_), mtl::Arg::V(a)};
    d.grid[0] = HC;
    d.grid[1] = (uint32_t) ntok;
    d.tg[0] = 256;
    push(ds, d);
}

// the decode window's mixers of every extra step at once (mixers: lp_rs / lp_am / lp_dm from m_prev into lp_D_, each beside
// one of the entry's three barrier groups; lp_apply then adds step i's)
namespace { struct LpM { uint32_t hcd, n, hc, rank, ntok; float eps; }; }

// anchor_ / mprev_ hold the materialized rows: R_ = WorkspaceEntry(anchor, m_prev)
void Window::lp_entry(std::vector<mtl::Dispatch>& ds, int ntok, const mtl::Buffer& R, bool mixers) {
    const int S = lp_ce_ - lp_cs_;
    const LpM m{(uint32_t) G_HCD, (uint32_t) N, (uint32_t) HC, (uint32_t) lp_mrank_, (uint32_t) ntok, 1e-6f};
    lp_gn(ds, lp_mprev_, lp_ns_w_, lp_cat_, 2 * G_HCD, 0, nullptr, ntok);
    nb_ = true;
    lp_gn(ds, lp_anchor_, lp_na_w_, lp_cat_, 2 * G_HCD, G_HCD, &lp_rms_, ntok);
    if (mixers) {   // lp_rs beside the entry's norms (it reads m_prev only)
        mtl::Dispatch r;
        r.p = P(lp_lib_, "lp_rs", {}, "lp_rs");
        r.args = {mtl::Arg::B(lp_mprev_), mtl::Arg::B(lp_rsb_), mtl::Arg::V(m)};
        r.grid[0] = HC; r.grid[1] = (uint32_t) ntok; r.tg[0] = 256;
        nb_ = true;
        push(ds, r);
    }
    {
        struct LpA { uint32_t n_in, rt, x_stride, r0; } aa{(uint32_t) (2 * G_HCD), (uint32_t) lp_erank_, (uint32_t) (2 * G_HCD), 0u};
        mtl::Dispatch a;
        a.p = P(lp_lib_, "lp_a", {}, "lp_a");
        a.args = {mtl::Arg::B(lp_ea_), mtl::Arg::B(lp_cat_), mtl::Arg::B(lp_tmpE_), mtl::Arg::V(aa)};
        a.grid[0] = (uint32_t) lp_erank_; a.grid[1] = (uint32_t) ntok; a.tg[0] = 256;
        push(ds, a);
    }
    if (mixers) {   // lp_am beside the entry's A step (both after the norms)
        mtl::Dispatch a;
        a.p = P(lp_lib_, "lp_am", {}, "lp_am");
        a.args = {mtl::Arg::B(lp_ma_), mtl::Arg::B(lp_mn_), mtl::Arg::B(lp_mprev_), mtl::Arg::B(lp_rsb_), mtl::Arg::B(lp_tmpM_), mtl::Arg::V(m)};
        a.grid[0] = (uint32_t) lp_mrank_; a.grid[1] = (uint32_t) S; a.tg[0] = 256;
        nb_ = true;
        push(ds, a);
    }
    if (lp_drm_) lp_dvrr(ds, ntok, lp_tmpE_, lp_eb_, 0, lp_erank_, lp_anchor_);   // (after the A step: new barrier groups)
    LpE e{(uint32_t) G_HCD, (uint32_t) N, (uint32_t) HC, (uint32_t) lp_erank_, lp_drm_ ? 1u : 0u};
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_entry", {}, "lp_entry");
    d.args = {mtl::Arg::B(lp_anchor_), mtl::Arg::B(lp_cat_), mtl::Arg::B(lp_rms_), mtl::Arg::B(lp_tmpE_), mtl::Arg::B(lp_eb_),
              mtl::Arg::B(lp_gs_), mtl::Arg::B(lp_gm_), mtl::Arg::B(R), mtl::Arg::V(e), mtl::Arg::B(lp_De_), mtl::Arg::B(lp_ratio_)};
    d.grid[0] = (G_HCD + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
    if (mixers) {   // lp_dm beside the entry's last step
        mtl::Dispatch b;
        b.p = P(lp_lib_, "lp_dm", {}, "lp_dm");
        b.args = {mtl::Arg::B(lp_tmpM_), mtl::Arg::B(lp_mb_), mtl::Arg::B(lp_D_), mtl::Arg::V(m)};
        b.grid[0] = (G_HCD + 255) / 256; b.grid[1] = (uint32_t) S; b.tg[0] = 256;
        nb_ = true;
        push(ds, b);
    }
}

// R_ (materialized) = Mixer_i(R_, m_prev)
void Window::lp_mix(std::vector<mtl::Dispatch>& ds, int i, int ntok, const mtl::Buffer& R) {
    if (!lp_mhas_.empty() && !lp_mhas_[(size_t) i]) return;   // no mixer at this step: the identity
    const size_t mo = (size_t) i * G_HCD * 4, ao = (size_t) i * lp_mrank_ * G_HCD * 4;   // step i in the concatenated weights
    lp_gn(ds, lp_mprev_, lp_mn_, lp_u_, G_HCD, 0, nullptr, ntok, mo);
    {
        struct LpA { uint32_t n_in, rt, x_stride, r0; } aa{(uint32_t) G_HCD, (uint32_t) lp_mrank_, (uint32_t) G_HCD, 0u};
        mtl::Dispatch a;
        a.p = P(lp_lib_, "lp_a", {}, "lp_a");
        a.args = {mtl::Arg::B(lp_ma_, ao), mtl::Arg::B(lp_u_), mtl::Arg::B(lp_tmpE_), mtl::Arg::V(aa)};
        a.grid[0] = (uint32_t) lp_mrank_; a.grid[1] = (uint32_t) ntok; a.tg[0] = 256;
        push(ds, a);
    }
    if (lp_drm_) lp_dvrr(ds, ntok, lp_tmpE_, lp_mb_, ao, lp_mrank_, R);
    LpE e{(uint32_t) G_HCD, (uint32_t) N, (uint32_t) HC, (uint32_t) lp_mrank_, lp_drm_ ? 1u : 0u};
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_mix", {}, "lp_mix");
    d.args = {mtl::Arg::B(R), mtl::Arg::B(lp_tmpE_), mtl::Arg::B(lp_mb_, ao), mtl::Arg::B(lp_mg_, mo),
              mtl::Arg::B(lp_mdk_, mo), mtl::Arg::V(e), mtl::Arg::B(lp_De_), mtl::Arg::B(lp_ratio_)};
    d.grid[0] = (G_HCD + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}

// R_ (the window's rows): the pending HC write applied (gr_norm's), copied to copy_to, then the mixer of step mix_step (lp_D_)
void Window::lp_apply(std::vector<mtl::Dispatch>& ds, int ntok, bool apply, const mtl::Buffer* copy_to, int mix_step) {
    if (mix_step >= 0 && !lp_mhas_.empty() && !lp_mhas_[(size_t) mix_step]) mix_step = -1;   // no mixer at this step
    if (mix_step >= 0 && lp_drm_) {   // the ratio needs R after the apply: apply (and copy) first, then the ratio, then the mix
        if (apply || copy_to) lp_apply(ds, ntok, apply, copy_to, -1);
        LpR r{(uint32_t) N, (uint32_t) HC, (uint32_t) G_HCD, (uint32_t) G_HCD};
        mtl::Dispatch q;
        q.p = P(lp_lib_, "lp_rr", {}, "lp_rr");
        q.args = {mtl::Arg::B(R_), mtl::Arg::B(lp_D_, (size_t) mix_step * 8 * G_HCD * 4), mtl::Arg::B(lp_ratio_), mtl::Arg::V(r)};
        q.grid[0] = HC; q.grid[1] = (uint32_t) ntok; q.tg[0] = 256;
        push(ds, q);
        apply = false; copy_to = nullptr;
    }
    struct LpAp { uint32_t hcd, n, hc, ntok, apply, copy, mix, step, drm; } a{(uint32_t) G_HCD, (uint32_t) N, (uint32_t) HC, (uint32_t) ntok,
                                                                         apply ? 1u : 0u, copy_to ? 1u : 0u, mix_step >= 0 ? 1u : 0u,
                                                                         (uint32_t) std::max(0, mix_step), lp_drm_ ? 1u : 0u};
    mtl::Dispatch d;
    d.p = P(lp_lib_, "lp_apply", {}, "lp_apply");
    d.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(copy_to ? *copy_to : lp_dummy_),
              mtl::Arg::B(lp_D_), mtl::Arg::B(lp_mg_), mtl::Arg::B(lp_mdk_), mtl::Arg::V(a), mtl::Arg::B(lp_ratio_)};
    d.grid[0] = (G_HCD + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}

// layers 1 .. G_NL-1 of a window (layer 0 and the PLE block are the caller's), with the extra core pass
void Window::lp_layers(std::vector<mtl::Dispatch>& ds, int ntok, int64_t pos0, std::vector<size_t>& lstart) {
    if (lp_on_ && (lp_dec_on_ & 4) && ntok <= MAXT) {   // the decode window: fused applies, the mixers precomputed
        for (int l = 1; l < G_NL; ++l) {
            if (l == lp_cs_) {   // the anchor: the prelude's output
                lp_apply(ds, ntok, true, &lp_anchor_, -1);
                lp_noapply_ = true;
            }
            if (l == lp_ce_) {   // core pass 0 done: m_prev, the entry (with every step's mixer beside it), the extra pass
                lp_apply(ds, ntok, true, &lp_mprev_, -1);
                lp_entry(ds, ntok, R_, true);
                lp_pass_ = 1;
                for (int i = 0; i < lp_ce_ - lp_cs_; ++i) {
                    lp_apply(ds, ntok, i > 0, nullptr, i);
                    lp_noapply_ = true;
                    layer(ds, lp_cs_ + i, ntok, pos0);
                }
                lp_pass_ = 0;
                lp_apply(ds, ntok, true, nullptr, -1);   // the coda starts from the materialized m (LoopCD off)
                lp_noapply_ = true;
            }
            lstart[(size_t) l] = ds.size();
            layer(ds, l, ntok, pos0);
        }
        return;
    }
    for (int l = 1; l < G_NL; ++l) {
        if (lp_on_ && l == lp_cs_) {   // the anchor: the prelude's output
            lp_materialize(ds, ntok);
            lp_copy(ds, R_, lp_anchor_, ntok);
            lp_noapply_ = true;
        }
        if (lp_on_ && l == lp_ce_) {   // core pass 0 done: m_prev, then the extra pass over the same layers
            lp_materialize(ds, ntok);
            lp_copy(ds, R_, lp_mprev_, ntok);
            lp_entry(ds, ntok, R_);
            lp_pass_ = 1;
            for (int i = 0; i < lp_ce_ - lp_cs_; ++i) {
                if (i > 0) lp_materialize(ds, ntok);
                lp_mix(ds, i, ntok, R_);
                lp_noapply_ = true;
                layer(ds, lp_cs_ + i, ntok, pos0);
            }
            lp_pass_ = 0;
            lp_materialize(ds, ntok);   // the coda starts from the materialized m (LoopCD off)
            lp_noapply_ = true;
        }
        lstart[(size_t) l] = ds.size();
        layer(ds, l, ntok, pos0);
    }
}

// the prompt chain's scratch: allocated with the chain's buffers (pc_setup), swapped with the window's for a chunk
void Window::lp_swap_scratch() {
    std::swap(lp_anchor_, lpp_anchor_); std::swap(lp_mprev_, lpp_mprev_); std::swap(lp_cat_, lpp_cat_); std::swap(lp_rms_, lpp_rms_);
    std::swap(lp_u_, lpp_u_); std::swap(lp_tmpE_, lpp_tmpE_); std::swap(lp_dummy_, lpp_dummy_);
    std::swap(lp_De_, lpp_De_); std::swap(lp_ratio_, lpp_ratio_);
    for (int i = 0; i < 4; ++i) std::swap(lp_tmp_[i], lpp_tmp_[i]);
}
void Window::lp_pc_alloc(size_t rows, const std::function<mtl::Buffer(size_t)>& alloc) {
    lpp_anchor_ = alloc(4 * rows * G_HCD); lpp_mprev_ = alloc(4 * rows * G_HCD); lpp_cat_ = alloc(4 * rows * 2 * G_HCD);
    lpp_rms_ = alloc(4 * rows * HC); lpp_u_ = alloc(4 * rows * G_HCD); lpp_dummy_ = alloc(4 * rows * HC);
    lpp_De_ = alloc(4 * rows * G_HCD); lpp_ratio_ = alloc(4 * rows * HC);
    lpp_tmpE_ = alloc(4 * rows * (size_t) std::max(lp_erank_, lp_mrank_));
    for (auto& b : lpp_tmp_) b = alloc(4 * rows * 128);
}

// ---- STRATA_LOOP_SELFTEST=1: the kernels on random rows against the CPU
bool Window::lp_selftest(std::string& err) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };
    auto up = [&](const std::vector<float>& v) { mtl::Buffer b = cx_->alloc(v.size() * 4); std::memcpy(b.ptr, v.data(), v.size() * 4); return b; };
    const int nt = 3;
    double worst = 0;
    auto cmp = [&](const char* what, const float* gpu, const std::vector<float>& cpu) {
        double m = 0, s = 0;
        for (size_t i = 0; i < cpu.size(); ++i) { m = std::max(m, (double) std::fabs(gpu[i] - cpu[i])); s = std::max(s, (double) std::fabs(cpu[i])); }
        const double rel = m / std::max(s, 1e-9);
        std::fprintf(stderr, "strata loop selftest: %-10s max |diff| %.3g (rel %.3g)\n", what, m, rel);
        worst = std::max(worst, rel);
    };
    // lp_a + lp_b on a GDN-like group: x 2560, rank 16 + 16, outputs 10240 / 48
    {
        const int in = N, r1 = 16, r2 = 16, o1 = 10240, o2 = 48, xs = N;
        auto A = rnd((size_t) (r1 + r2) * in), x = rnd((size_t) MAXT * xs), B1 = rnd((size_t) o1 * r1), B2 = rnd((size_t) o2 * r2);
        auto y1 = rnd((size_t) nt * o1), y2 = rnd((size_t) nt * o2);
        LpL L; LpG& g = L.gA;
        g.A = up(A); g.n_in = in; g.rt = r1 + r2; g.tg = {LT_QKV, LT_A};
        L.t[LT_QKV] = {up(B1), o1, r1, 0}; L.t[LT_A] = {up(B2), o2, r2, r1};
        Act xa; xa.b = up(x); xa.n = xs;
        mtl::Buffer Y1 = up(y1), Y2 = up(y2);
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        lp_group(ds, L, g, 0, xa, nt, {{LT_QKV, &Y1, 0, (size_t) o1}, {LT_A, &Y2, 0, (size_t) o2}});
        cx_->run_graph(ds);
        std::vector<float> c1 = y1, c2 = y2;
        for (int t = 0; t < nt; ++t) {
            std::vector<double> tmp((size_t) (r1 + r2));
            for (int r = 0; r < r1 + r2; ++r) { double s = 0; for (int k = 0; k < in; ++k) s += (double) A[(size_t) r * in + k] * x[(size_t) t * xs + k]; tmp[(size_t) r] = s; }
            for (int o = 0; o < o1; ++o) { double s = 0; for (int r = 0; r < r1; ++r) s += tmp[(size_t) r] * B1[(size_t) o * r1 + r]; c1[(size_t) t * o1 + o] += (float) s; }
            for (int o = 0; o < o2; ++o) { double s = 0; for (int r = 0; r < r2; ++r) s += tmp[(size_t) (r1 + r)] * B2[(size_t) o * r2 + r]; c2[(size_t) t * o2 + o] += (float) s; }
        }
        cmp("lora qkv", Y1.as<float>(), c1);
        cmp("lora a", Y2.as<float>(), c2);
    }
    // the entry and the mixer on random rows with the loaded weights
    {
        auto an = rnd((size_t) MAXT * G_HCD), mp = rnd((size_t) MAXT * G_HCD);
        std::memcpy(lp_anchor_.ptr, an.data(), an.size() * 4);
        std::memcpy(lp_mprev_.ptr, mp.data(), mp.size() * 4);
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        lp_entry(ds, nt, R_);
        cx_->run_graph(ds);
        std::vector<float> R1(R_.as<float>(), R_.as<float>() + (size_t) nt * G_HCD);
        auto gnorm = [&](const float* x, const float* w, float* y, float* rms) {
            for (int c = 0; c < HC; ++c) {
                double ss = 0; for (int d = 0; d < N; ++d) ss += (double) x[c * N + d] * x[c * N + d];
                const double ms = ss / N + 1e-6;
                if (rms) rms[c] = (float) std::sqrt(ms);
                for (int d = 0; d < N; ++d) y[c * N + d] = (float) (x[c * N + d] / std::sqrt(ms) * w[c * N + d]);
            }
        };
        const float *nsw = lp_ns_w_.as<float>(), *naw = lp_na_w_.as<float>(), *ea = lp_ea_.as<float>(), *eb = lp_eb_.as<float>(),
                    *gs = lp_gs_.as<float>(), *gm = lp_gm_.as<float>();
        std::vector<float> want((size_t) nt * G_HCD);
        for (int t = 0; t < nt; ++t) {
            std::vector<float> cat((size_t) 2 * G_HCD), rms(HC);
            gnorm(&mp[(size_t) t * G_HCD], nsw, cat.data(), nullptr);
            gnorm(&an[(size_t) t * G_HCD], naw, cat.data() + G_HCD, rms.data());
            std::vector<double> tmp((size_t) lp_erank_);
            for (int r = 0; r < lp_erank_; ++r) { double s = 0; for (int k = 0; k < 2 * G_HCD; ++k) s += (double) ea[(size_t) r * 2 * G_HCD + k] * cat[(size_t) k]; tmp[(size_t) r] = s; }
            for (int j = 0; j < G_HCD; ++j) {
                double d = 0; for (int r = 0; r < lp_erank_; ++r) d += tmp[(size_t) r] * eb[(size_t) j * lp_erank_ + r];
                const double a = an[(size_t) t * G_HCD + j], sh = (double) cat[(size_t) j] * rms[(size_t) (j / N)];
                want[(size_t) t * G_HCD + j] = (float) (a + gs[j] * (sh - a) + gm[j] * d);
            }
        }
        cmp("entry", R1.data(), want);
        // the mixer step 5 on R1
        ds.clear();
        nb_ = false;
        lp_mix(ds, 5, nt, R_);
        cx_->run_graph(ds);
        const float *mw = lp_mn_.as<float>() + 5 * G_HCD, *ma = lp_ma_.as<float>() + (size_t) 5 * lp_mrank_ * G_HCD,
                    *mb = lp_mb_.as<float>() + (size_t) 5 * G_HCD * lp_mrank_, *mg = lp_mg_.as<float>() + 5 * G_HCD,
                    *mdk = lp_mdk_.as<float>() + 5 * G_HCD;
        std::vector<float> want2((size_t) nt * G_HCD);
        for (int t = 0; t < nt; ++t) {
            std::vector<float> u((size_t) G_HCD);
            gnorm(&mp[(size_t) t * G_HCD], mw, u.data(), nullptr);
            std::vector<double> tmp((size_t) lp_mrank_);
            for (int r = 0; r < lp_mrank_; ++r) { double s = 0; for (int k = 0; k < G_HCD; ++k) s += (double) ma[(size_t) r * G_HCD + k] * u[(size_t) k]; tmp[(size_t) r] = s; }
            for (int j = 0; j < G_HCD; ++j) {
                double d = 0; for (int r = 0; r < lp_mrank_; ++r) d += tmp[(size_t) r] * mb[(size_t) j * lp_mrank_ + r];
                const double x = R1[(size_t) t * G_HCD + j];
                want2[(size_t) t * G_HCD + j] = (float) (x + mdk[j] * x + mg[j] * d);
            }
        }
        cmp("mixer", R_.as<float>(), want2);
        std::memset(R_.ptr, 0, R_.bytes);
    }
    // the decode window's fused path (lp_apply + the precomputed mixers) against the first port's (materialize + lp_mix), GPU to GPU
    {
        const int i = 5;
        auto rr = rnd((size_t) nt * G_HCD), bb = rnd((size_t) nt * N), ij = rnd((size_t) nt * HC), mp = rnd((size_t) MAXT * G_HCD);
        std::memcpy(lp_mprev_.ptr, mp.data(), mp.size() * 4);
        std::memcpy(bo_.ptr, bb.data(), bb.size() * 4);
        std::memcpy(inj_[cur_inj_].ptr, ij.data(), ij.size() * 4);
        std::memcpy(R_.ptr, rr.data(), rr.size() * 4);
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        lp_materialize(ds, nt);
        lp_mix(ds, i, nt, R_);
        cx_->run_graph(ds);
        std::vector<float> want3(R_.as<float>(), R_.as<float>() + (size_t) nt * G_HCD);
        std::memcpy(R_.ptr, rr.data(), rr.size() * 4);
        ds.clear();
        nb_ = false;
        lp_entry(ds, nt, lp_u_, true);   // (its own rows to scratch: only the mixers beside it matter here)
        lp_apply(ds, nt, true, nullptr, i);
        cx_->run_graph(ds);
        cmp("fused mix", R_.as<float>(), want3);
        std::memset(R_.ptr, 0, R_.bytes); std::memset(bo_.ptr, 0, bo_.bytes); std::memset(inj_[cur_inj_].ptr, 0, inj_[cur_inj_].bytes);
    }
    if (worst > 1e-4) { err = "strata loop selftest: the kernels disagree with the CPU"; return false; }
    std::fprintf(stderr, "strata loop selftest: ok\n");
    return true;
}

// STRATA_LOOP_AB=T (measurement): the decode window of T tokens with the head in the first port's dispatches against the
// current ones, in one process: at the 20th cached one, its list is kept, the mode flips and that window shape is built again;
// at its next use the two lists run alternately (20 warm-ups each, then 60 rounds), the GPU ms medians printed.
void Window::lp_ab_hook(Cached& c, int key, int Tn, bool head) {
    static const int ab = std::getenv("STRATA_LOOP_AB") ? std::atoi(std::getenv("STRATA_LOOP_AB")) : 0;
    static int seen = 0, state = 0, ab_key = -1;
    static std::vector<mtl::Dispatch> first;
    static int first_mask = 0;
    (void) key; (void) ab_key;
    if (ab != Tn || !head || stream_ || state == 2) return;
    if (state == 0 && ++seen == 20) {   // every window shape built again in the other mode (mask <-> 0)
        first = c.ds; first_mask = lp_dec_on_; state = 1;
        lp_dec_on_ = lp_dec_on_ ? 0 : lp_dec_mask_;
        lp_ab_clear_ = true;
        return;
    }
    if (state != 1) return;
    state = 2;
    const std::vector<mtl::Dispatch>& a = first;
    const std::vector<mtl::Dispatch>& b = c.ds;
    for (int i = 0; i < 20; ++i) { cx_->run_graph(a); cx_->run_graph(b); }
    std::vector<double> ta, tb;
    for (int i = 0; i < 60; ++i) {
        if (i % 2) { ta.push_back(1000.0 * cx_->run_graph(a)); tb.push_back(1000.0 * cx_->run_graph(b)); }
        else { tb.push_back(1000.0 * cx_->run_graph(b)); ta.push_back(1000.0 * cx_->run_graph(a)); }
    }
    std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end());
    auto groups = [](const std::vector<mtl::Dispatch>& v) { size_t g = 0; for (size_t i = 0; i < v.size(); ++i) if (i == 0 || v[i].barrier) ++g; return g; };
    char na[16], nb[16];
    std::snprintf(na, sizeof na, "mask%d", first_mask);
    std::snprintf(nb, sizeof nb, "mask%d", lp_dec_on_);
    std::fprintf(stderr, "strata loop ab: T%d %s %.3f ms (p10 %.3f p90 %.3f, %zu disp %zu groups) | %s %.3f ms (p10 %.3f p90 %.3f, %zu disp %zu groups)\n",
                 Tn, na, ta[30], ta[6], ta[54], a.size(), groups(a), nb, tb[30], tb[6], tb[54], b.size(), groups(b));
    std::fflush(stderr);
}

// STRATA_LOOP_FLIP=K (measurement): during real decoding, the mode flips (mask <-> 0) every K cached windows (every window shape
// is built again after a flip; those rebuilds are not counted), and the GPU ms of each counted window is added per mode and width.
// Every 500 counted windows: per mode the windows and mean ms per width, and both modes' mean over the same width mix.
void Window::lp_flip_count(int Tn, double gpu_ms) {
    static const int K = std::getenv("STRATA_LOOP_FLIP") ? std::atoi(std::getenv("STRATA_LOOP_FLIP")) : 0;
    if (K <= 0) return;
    static double sum[2][MAXT + 1] = {};
    static long cnt[2][MAXT + 1] = {};
    static long n = 0;
    const int m = lp_dec_on_ ? 1 : 0;
    if (Tn >= 1 && Tn <= MAXT && gpu_ms > 0 && gpu_ms < 1000) { sum[m][Tn] += gpu_ms; cnt[m][Tn] += 1; }   // (a rare bogus GPU time)
    if (++n % K == 0) { lp_dec_on_ = lp_dec_on_ ? 0 : lp_dec_mask_; lp_ab_clear_ = true; }
    if (n % 500 == 0) {
        double mix[2] = {0, 0};
        long tot = 0;
        std::string line[2];
        for (int t = 1; t <= MAXT; ++t) {
            const long both = cnt[0][t] + cnt[1][t];
            if (cnt[0][t] && cnt[1][t]) {
                for (int k = 0; k < 2; ++k) mix[k] += both * (sum[k][t] / cnt[k][t]);
                tot += both;
            }
            for (int k = 0; k < 2; ++k) {
                char b[64];
                std::snprintf(b, sizeof b, " T%d %ld x %.3f", t, cnt[k][t], cnt[k][t] ? sum[k][t] / cnt[k][t] : 0.0);
                line[k] += b;
            }
        }
        std::fprintf(stderr, "strata loop flip: %ld windows; mixed-width mean: mask0 %.3f ms, mask%d %.3f ms (%+.1f%%)\n", n,
                     tot ? mix[0] / tot : 0.0, lp_dec_mask_, tot ? mix[1] / tot : 0.0, tot && mix[0] > 0 ? 100.0 * (mix[1] / mix[0] - 1.0) : 0.0);
        std::fprintf(stderr, "strata loop flip:   mask0%s\nstrata loop flip:   mask%d%s\n", line[0].c_str(), lp_dec_mask_, line[1].c_str());
        std::fflush(stderr);
    }
}

// The session the window binds gets the extra pass's states after the stock ones: 4 more QsaStates (bound to the extra
// kq_ / vq_ / ... by bind_session, with an indexer block_pos scratch each) and 12 more GDN rows (a host buffer: on Metal
// the running state lives in the window, the session's rows are only sized and checked).  conversation_session_sizes
// counts them (window_extra_layers), so checkpoints, parked images, their validation and the RAM estimates all include
// the extra pass.  Only for the whole model's session (no layer carve).
void Window::lp_extend_session(const strata::core::ModelGeometry& g, strata::core::SessionState& ss) {
    const int64_t nq = G_NL / G_QI, ng = G_NGDN;
    if (!ss.qsa_states || ss.qsa_ord0 != 0 || ss.qsa_alloc != nq || ss.gdn_alloc != ng) {
        std::fprintf(stderr, "strata loop: the session is carved (qsa %lld+%lld, gdn %lld): its images do not carry the extra pass\n",
                     (long long) ss.qsa_ord0, (long long) ss.qsa_alloc, (long long) ss.gdn_alloc);
        return;
    }
    strata::core::ConversationStateSizes z;
    std::string e;
    if (!strata::core::conversation_state_sizes(g, z, e) || g.n_gdn_layers() <= 0) {
        std::fprintf(stderr, "strata loop: conversation sizes: %s\n", e.c_str());
        return;
    }
    const size_t row = z.gdn / (size_t) g.n_gdn_layers();
    auto* arr = new strata::core::QsaState[(size_t) (nq + lp_nq_x_)]();
    for (int64_t j = 0; j < nq; ++j) arr[j] = ss.qsa_states[j];
    lp_bpos_.assign((size_t) lp_nq_x_, 0);
    for (int k = 0; k < lp_nq_x_; ++k) arr[nq + k].idx_block_pos = &lp_bpos_[(size_t) k];
    float* gs = (float*) std::calloc((size_t) (ng + lp_ngdn_x_) * row, 1);
    if (!gs) { delete[] arr; std::fprintf(stderr, "strata loop: no memory for the session's extra rows\n"); return; }
    // (not copied from the session's rows: on Metal they are never written or read - the running state is the window's -
    // and they need not be host-readable; only their size and presence are checked)
    ss.qsa_states = arr;   // (the session's own array and rows stay allocated: the arena owns them)
    ss.qsa_alloc = nq + lp_nq_x_;
    ss.gdn_state = gs;
    ss.gdn_alloc = ng + lp_ngdn_x_;
    lp_sess_ext_ = true;
    std::fprintf(stderr, "strata loop: the session carries the extra pass: %lld QSA states, %lld GDN rows (parking on)\n",
                 (long long) ss.qsa_alloc, (long long) ss.gdn_alloc);
}

// the serve loop, per request (generate.cpp, loop=0|1): the extra pass on or off for the windows that follow.  Every encoded
// window shape is built again in the new mode; the states stay (the extra pass's are unused while off, and the serve loop
// keeps the two modes' conversations apart).  The GPU is idle between requests.
bool Window::lp_set_active(bool on) {
    if (!lp_loaded_) return false;
    if (lp_on_ != on) {
        if (pend_fold_ > 0) {   // the last commit's fold in the mode its windows ran in (as checkpoint_save does)
            std::vector<mtl::Dispatch> ds;
            nb_ = false;
            fold(ds, pend_fold_, 1 - hp_);
            cx_->run_graph(ds);
            pend_fold_ = 0;
        }
        lp_on_ = on;
        wcache_.clear();
        static const bool say = std::getenv("STRATA_LOOP_SAY") != nullptr;
        if (say) std::fprintf(stderr, "strata loop: %s\n", on ? "two passes (thinking)" : "one pass (no thinking)");
    }
    return true;
}
