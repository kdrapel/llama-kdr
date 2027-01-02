#include "models.h"
#include "ggml-fitq.h"

#include <array>
#include <cstdlib>
#include <cstring>

namespace {

static bool json_find_string_value(const std::string & json, const std::string & key, std::string & out, size_t start = 0, size_t end = std::string::npos) {
    if (end == std::string::npos) {
        end = json.size();
    }
    const std::string needle = "\"" + key + "\":\"";
    const size_t pos = json.find(needle, start);
    if (pos == std::string::npos || pos >= end) {
        return false;
    }
    const size_t val_start = pos + needle.size();
    const size_t val_end   = json.find('"', val_start);
    if (val_end == std::string::npos || val_end > end) {
        return false;
    }
    out = json.substr(val_start, val_end - val_start);
    return true;
}

static bool json_find_number_value(const std::string & json, const std::string & key, double & out, size_t start, size_t end) {
    const std::string needle = "\"" + key + "\":";
    const size_t pos = json.find(needle, start);
    if (pos == std::string::npos || pos >= end) {
        return false;
    }
    const char * p = json.c_str() + pos + needle.size();
    char * endptr = nullptr;
    out = std::strtod(p, &endptr);
    return endptr != p;
}

static void parse_fitq_meta(
        const std::string & manifest,
        const std::string & tensor_map,
        std::unordered_map<std::string, llama_model_muse_glimmer::fitq_linear_meta> & out_meta) {
    // tensor_map maps "<sf_name>.streams" -> "<gguf_base>.streams"
    const std::string suffix = ".streams";
    size_t pos = 0;
    while ((pos = tensor_map.find('"', pos)) != std::string::npos) {
        const size_t k_start = pos + 1;
        const size_t k_end = tensor_map.find('"', k_start);
        if (k_end == std::string::npos) break;
        const size_t v_quote1 = tensor_map.find('"', k_end + 1);
        if (v_quote1 == std::string::npos) break;
        const size_t v_start = v_quote1 + 1;
        const size_t v_end = tensor_map.find('"', v_start);
        if (v_end == std::string::npos) break;
        pos = v_end + 1;

        const std::string sf_key   = tensor_map.substr(k_start, k_end - k_start);
        const std::string gguf_key = tensor_map.substr(v_start, v_end - v_start);
        if (sf_key.size() <= suffix.size() || sf_key.compare(sf_key.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        if (gguf_key.size() <= suffix.size() || gguf_key.compare(gguf_key.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string sf_base   = sf_key.substr(0, sf_key.size() - suffix.size());
        const std::string gguf_base = gguf_key.substr(0, gguf_key.size() - suffix.size());

        const std::string entry_needle = "\"" + sf_base + "\":{";
        const size_t entry_pos = manifest.find(entry_needle);
        if (entry_pos == std::string::npos) {
            throw std::runtime_error("FITQ manifest missing entry for " + sf_base);
        }
        const size_t obj_start = entry_pos + entry_needle.size() - 1;
        int depth = 0;
        size_t obj_end = obj_start;
        for (; obj_end < manifest.size(); ++obj_end) {
            if (manifest[obj_end] == '{') depth++;
            else if (manifest[obj_end] == '}') {
                depth--;
                if (depth == 0) break;
            }
        }

        std::string code_str;
        double unit_d = 0.0, rot_in_d = 1.0, rot_out_d = 1.0;
        if (!json_find_string_value(manifest, "code", code_str, obj_start, obj_end)) {
            throw std::runtime_error("FITQ manifest missing code for " + sf_base);
        }
        const int32_t code_id = ggml_fitq_code_from_name(code_str.c_str());
        if (code_id < 0) {
            throw std::runtime_error("FITQ unsupported code '" + code_str + "' for " + sf_base);
        }
        if (!json_find_number_value(manifest, "unit", unit_d, obj_start, obj_end)) {
            throw std::runtime_error("FITQ manifest missing unit for " + sf_base);
        }
        json_find_number_value(manifest, "rot_in", rot_in_d, obj_start, obj_end);
        json_find_number_value(manifest, "rot_out", rot_out_d, obj_start, obj_end);

        llama_model_muse_glimmer::fitq_linear_meta m;
        m.code_id = code_id;
        m.unit    = (float) unit_d;
        m.rot_in  = (int32_t) rot_in_d;
        m.rot_out = (int32_t) rot_out_d;
        out_meta[gguf_base] = m;
    }
}

static bool fitq_can_fuse_in_a8(const llama_model_muse_glimmer::fitq_linear & lin) {
    return lin.rot_in == 128 && lin.in_signs != nullptr && ggml_fitq_get_code_info(lin.code_id).V == 4;
}

static ggml_tensor * build_fitq_mm(
        ggml_context * ctx0,
        const llama_model_muse_glimmer::fitq_linear & lin,
        ggml_tensor * x,
        bool input_already_rotated) {
    ggml_tensor * cur = x;
    if (!input_already_rotated && lin.rot_in > 1) {
        const int32_t mode = fitq_can_fuse_in_a8(lin) ? 2 : 0;
        cur = ggml_fitq_hadamard(ctx0, cur, lin.in_signs, lin.rot_in, mode);
    }
    ggml_tensor * out_signs = (lin.rot_out > 1) ? lin.out_signs : nullptr;
    cur = ggml_fitq_mul_mat(ctx0, lin.streams, lin.s_row, cur, out_signs, lin.code_id, lin.unit, out_signs ? lin.rot_out : 1);
    return cur;
}

} // namespace

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    std::string fitq_fmt;
    if (ml.get_key("fitq.format", fitq_fmt, false) && fitq_fmt == "FITQ") {
        is_fitq = true;
        hparams.rope_type = LLAMA_ROPE_TYPE_NEOX;

        std::string manifest;
        std::string tensor_map;
        ml.get_key("fitq.manifest", manifest, true);
        ml.get_key("fitq.tensor_map", tensor_map, true);
        parse_fitq_meta(manifest, tensor_map, fitq_meta);
        LLAMA_LOG_INFO("%s: loaded FITQ 2.0 metadata for %zu linear tensors\n", __func__, fitq_meta.size());
    }

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (!is_fitq) {
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
            layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

            create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

            layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
            layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        }
        return;
    }

    auto load_fitq_lin = [&](enum llm_tensor t, int bid, const std::string & base, int64_t K, int64_t N, ggml_tensor * in_signs, bool has_out_signs) -> fitq_linear {
        auto it = fitq_meta.find(base);
        if (it == fitq_meta.end()) {
            throw std::runtime_error("FITQ metadata missing for tensor " + base);
        }
        const auto & m = it->second;
        const struct ggml_fitq_code_info ci = ggml_fitq_get_code_info(m.code_id);

        fitq_linear lin;
        lin.code_id  = m.code_id;
        lin.unit     = m.unit;
        lin.rot_in   = m.rot_in;
        lin.rot_out  = m.rot_out;
        lin.in_signs = in_signs;
        lin.streams  = create_tensor(bid >= 0 ? tn(t, "weight.streams", bid) : tn(t, "weight.streams"), {ci.W, N / 16, K / 16}, 0);
        lin.s_row    = create_tensor(bid >= 0 ? tn(t, "weight.s_row", bid)   : tn(t, "weight.s_row"),   {N}, 0);
        if (has_out_signs && m.rot_out > 1) {
            lin.out_signs = create_tensor(bid >= 0 ? tn(t, "weight.out_signs", bid) : tn(t, "weight.out_signs"), {(N + 31) / 32}, 0);
        }
        return lin;
    };

    fitq_tok_embd_q      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight.q"), {n_embd, n_vocab}, 0);
    fitq_tok_embd_scales = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight.scales"), {n_vocab}, 0);
    output_norm          = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    ggml_tensor * out_in_signs = create_tensor(tn(LLM_TENSOR_OUTPUT, "in_signs"), {(n_embd + 31) / 32}, 0);
    fitq_output = load_fitq_lin(LLM_TENSOR_OUTPUT, -1, "output.weight", n_embd, n_vocab, out_in_signs, false);

    const int64_t n_q = n_embd_head_k * n_head;
    fitq_layers.resize(n_layer);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & fl    = fitq_layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);
        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_head_k}, 0);
        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), {n_embd}, 0);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), {n_embd}, 0);

        fl.in_signs_qkv      = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "in_signs", i), {(n_embd + 31) / 32}, 0);
        fl.in_signs_o        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "in_signs", i), {(n_q + 31) / 32}, 0);
        fl.in_signs_ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "in_signs", i), {(n_embd + 31) / 32}, 0);
        fl.in_signs_ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "in_signs", i), {(n_ff + 31) / 32}, 0);

        fl.wq        = load_fitq_lin(LLM_TENSOR_ATTN_Q,    i, p + "attn_q.weight",      n_embd, n_q,          fl.in_signs_qkv,      true);
        fl.wk        = load_fitq_lin(LLM_TENSOR_ATTN_K,    i, p + "attn_k.weight",      n_embd, n_embd_k_gqa, fl.in_signs_qkv,      true);
        fl.wv        = load_fitq_lin(LLM_TENSOR_ATTN_V,    i, p + "attn_v.weight",      n_embd, n_embd_v_gqa, fl.in_signs_qkv,      true);
        fl.wqkv_gate = load_fitq_lin(LLM_TENSOR_ATTN_GATE, i, p + "attn_gate.weight",   n_embd, n_q,          fl.in_signs_qkv,      true);
        fl.wo        = load_fitq_lin(LLM_TENSOR_ATTN_OUT,  i, p + "attn_output.weight", n_q,    n_embd,       fl.in_signs_o,        true);
        fl.ffn_gate  = load_fitq_lin(LLM_TENSOR_FFN_GATE,  i, p + "ffn_gate.weight",    n_embd, n_ff,         fl.in_signs_ffn_gate, true);
        fl.ffn_up    = load_fitq_lin(LLM_TENSOR_FFN_UP,    i, p + "ffn_up.weight",      n_embd, n_ff,         fl.in_signs_ffn_gate, true);
        fl.ffn_down  = load_fitq_lin(LLM_TENSOR_FFN_DOWN,  i, p + "ffn_down.weight",    n_ff,   n_embd,       fl.in_signs_ffn_down, true);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_muse_glimmer &>(model);
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    if (m.is_fitq) {
        const int64_t n_embd_inp = hparams.n_embd_inp();
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        ggml_tensor * embd0 = ggml_fitq_get_rows(ctx0, m.fitq_tok_embd_q, m.fitq_tok_embd_scales, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        ggml_tensor * embd1 = inp->embd;
        GGML_ASSERT(ggml_are_same_shape(embd0, embd1));
        GGML_ASSERT(ggml_are_same_stride(embd0, embd1));

        std::array<ggml_tensor *, 2> inps = { embd0, embd1 };
        const int idx = ubatch.token ? 0 : 1;
        inpL = ggml_build_forward_select(gf, inps.data(), 2, idx);
        res->t_inp_embd = inpL;

        res->add_input(std::move(inp));
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * attn_inp = cur;
            ggml_tensor * x_rot_qkv = nullptr;
            ggml_tensor * Qcur;
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;

            if (m.is_fitq) {
                const auto & fl = m.fitq_layers[il];
                const int32_t qkv_in_mode = (fitq_can_fuse_in_a8(fl.wq) && fitq_can_fuse_in_a8(fl.wk) && fitq_can_fuse_in_a8(fl.wv)) ? 2 : 0;
                x_rot_qkv = ggml_fitq_hadamard(ctx0, cur, fl.in_signs_qkv, fl.wq.rot_in, qkv_in_mode);
                Qcur = build_fitq_mm(ctx0, fl.wq, x_rot_qkv, true);
                Kcur = build_fitq_mm(ctx0, fl.wk, x_rot_qkv, true);
                Vcur = build_fitq_mm(ctx0, fl.wv, x_rot_qkv, true);
                Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
                Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
            } else {
                auto qkv = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
                Qcur = qkv.q;
                Kcur = qkv.k;
                Vcur = qkv.v;
            }

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
                if (x_rot_qkv) {
                    x_rot_qkv = (x_rot_qkv->type == GGML_TYPE_F32) ? ggml_get_rows(ctx0, x_rot_qkv, inp_out_ids) : nullptr;
                }
            }

            ggml_tensor * gate;
            if (m.is_fitq) {
                const auto & fl = m.fitq_layers[il];
                if (x_rot_qkv && fl.wqkv_gate.rot_in == fl.wq.rot_in && (x_rot_qkv->type == GGML_TYPE_F32 || fitq_can_fuse_in_a8(fl.wqkv_gate))) {
                    gate = build_fitq_mm(ctx0, fl.wqkv_gate, x_rot_qkv, true);
                } else {
                    gate = build_fitq_mm(ctx0, fl.wqkv_gate, attn_inp, false);
                }
            } else {
                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            }
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            if (m.is_fitq) {
                cur = build_fitq_mm(ctx0, m.fitq_layers[il].wo, cur, false);
            } else {
                cur = build_lora_mm(model.layers[il].wo, cur);
            }
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (m.is_fitq) {
            const auto & fl = m.fitq_layers[il];
            const int32_t ffn_in_mode = (fitq_can_fuse_in_a8(fl.ffn_gate) && fitq_can_fuse_in_a8(fl.ffn_up)) ? 2 : 0;
            ggml_tensor * x_rot = ggml_fitq_hadamard(ctx0, cur, fl.in_signs_ffn_gate, fl.ffn_gate.rot_in, ffn_in_mode);
            ggml_tensor * g = build_fitq_mm(ctx0, fl.ffn_gate, x_rot, true);
            ggml_tensor * u = build_fitq_mm(ctx0, fl.ffn_up,   x_rot, true);
            cur = ggml_mul(ctx0, ggml_silu(ctx0, g), u);
            cur = build_fitq_mm(ctx0, fl.ffn_down, cur, false);
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    if (m.is_fitq) {
        cur = build_fitq_mm(ctx0, m.fitq_output, cur, false);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
