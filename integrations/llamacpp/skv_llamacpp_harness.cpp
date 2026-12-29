// skv_llamacpp_harness.cpp -- End-to-end CPU integration harness for Job 32v1:
//   - parity-disabled : verify bit-exact 0.0 disabled/detached parity vs stock llama.cpp
//   - eval-prompts    : run tokenized prompts (prefill + optional greedy decode) and dump
//                       float32 logits + SKV routing/firing stats for PyTorch parity comparison
//   - bench           : benchmark CPU tok/s (bare vs custom_op SKV vs cb_eval SKV)

#include "llama.h"

#ifdef LLAMA_USE_SKV
#include <skv_engine.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------- tiny JSON helpers
struct PromptItem {
    int id = 0;
    std::string name;
    std::vector<int32_t> tokens;
};

static std::vector<PromptItem> load_prompts_tsv(const std::string & path) {
    // Simple line-oriented format: <id>\t<name>\t<tok0> <tok1> ...
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "ERROR: cannot open prompts file '%s'\n", path.c_str());
        std::exit(1);
    }
    std::vector<PromptItem> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string id_s, name, toks_s;
        if (!std::getline(ss, id_s, '\t')) continue;
        if (!std::getline(ss, name, '\t')) continue;
        if (!std::getline(ss, toks_s)) continue;
        PromptItem p;
        p.id = std::stoi(id_s);
        p.name = name;
        std::istringstream ts(toks_s);
        int32_t tok = 0;
        while (ts >> tok) {
            p.tokens.push_back(tok);
        }
        if (!p.tokens.empty()) {
            out.push_back(std::move(p));
        }
    }
    return out;
}

static void save_f32_bin(const std::string & path, const float * data, size_t n) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "ERROR: cannot write '%s'\n", path.c_str());
        std::exit(1);
    }
    out.write(reinterpret_cast<const char *>(data), (std::streamsize) (n * sizeof(float)));
}

static double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = q * (double) (v.size() - 1);
    const size_t lo = (size_t) std::floor(idx);
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - (double) lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// ----------------------------------------------------------------------------- cb_eval SKV comparator
#ifdef LLAMA_USE_SKV
struct CbEvalSkv {
    skv_engine  * eng  = nullptr;
    skv_session * sess = nullptr;
    skv_geom      geom = {};
    skv_params    params = {};
    int32_t ent_layer_start = 4;
    int32_t ent_layer_end   = 4;
    int32_t rel_layer       = 5;
    int32_t mem_layer_start = 10;
    int32_t mem_layer_end   = 17;
    int32_t skv_nthreads    = 1;
    bool    normalize_ent   = true;
    bool    normalize_mid   = true;
    bool    b1_active       = false;
    std::vector<float> q_ent_buf;
    std::vector<float> q_rel_buf;
    std::vector<float> q_mid_buf;
    uint64_t total_steps = 0;
    uint64_t total_fired = 0;
    uint64_t total_ns_hook = 0;

    static void l2_norm(const float * src, float * dst, int32_t d, float scale) {
        float ss = 0.0f;
        for (int32_t j = 0; j < d; ++j) ss += src[j] * src[j];
        const float inv = scale / std::max(std::sqrt(ss), 1e-12f);
        for (int32_t j = 0; j < d; ++j) dst[j] = src[j] * inv;
    }

    bool init(const llama_skv_config & cfg) {
        skv_open_opts oo = {};
        oo.kv_random = 1;
        oo.verify = cfg.verify_shard ? 1 : 0;
        oo.nthreads = std::max(1, cfg.skv_nthreads);
        int err = 0;
        eng = skv_open(cfg.shard_path, &oo, nullptr, &err);
        if (!eng) return false;
        skv_geometry(eng, &geom);
        skv_params_init(&params);
        int pid = SKV_PRESET_FAST;
        if (cfg.preset) {
            if (std::strcmp(cfg.preset, "balanced") == 0) pid = SKV_PRESET_BALANCED;
            else if (std::strcmp(cfg.preset, "strict") == 0) pid = SKV_PRESET_STRICT;
            else if (std::strcmp(cfg.preset, "exact") == 0) pid = SKV_PRESET_EXACT;
        }
        skv_params_use_preset(eng, pid, &params);
        params.mode = cfg.mode >= 0 ? cfg.mode : SKV_SIC;
        params.k = cfg.k_read > 0 ? cfg.k_read : 3;
        params.route = cfg.route_mode >= 0 ? cfg.route_mode : SKV_ROUTE_TOPK;
        params.route_latest = cfg.route_latest >= 0 ? cfg.route_latest : 0;
        params.rel_mode = cfg.rel_mode >= 0 ? cfg.rel_mode : SKV_REL_ARGMAX;
        params.veto_flags = cfg.veto_flags;
        params.tau = cfg.tau;
        params.tau_e = cfg.tau_e;
        params.tau_c1 = cfg.tau_c1;
        params.tau_r = cfg.tau_r;
        params.tau_ood = cfg.tau_ood;
        params.rel_margin = cfg.rel_margin;
        params.res_max = cfg.res_max;
        params.ent_margin = cfg.ent_margin;
        params.dec_margin = cfg.dec_margin;
        params.gated = 1;
        params.accumulate = 1;
        sess = skv_session_new(eng);
        skv_session_set_top_k_entities(sess, std::max(1, cfg.top_k_entities));
        ent_layer_start = cfg.ent_layer_start;
        ent_layer_end   = cfg.ent_layer_end;
        rel_layer       = cfg.rel_layer;
        mem_layer_start = cfg.mem_layer_start;
        mem_layer_end   = cfg.mem_layer_end;
        skv_nthreads    = std::max(1, cfg.skv_nthreads);
        normalize_ent   = cfg.normalize_ent;
        normalize_mid   = cfg.normalize_mid;
        q_mid_buf.resize((size_t) geom.d);
        return true;
    }

    ~CbEvalSkv() {
        if (sess) skv_session_free(sess);
        if (eng)  skv_free(eng);
    }

    bool parse_l_out(const char * name, int & il) const {
        if (std::strncmp(name, "l_out-", 6) != 0) return false;
        il = std::atoi(name + 6);
        if (ent_layer_start >= 0 && il >= ent_layer_start && il <= ent_layer_end) return true;
        if (rel_layer >= 0 && il == rel_layer) return true;
        if (il >= mem_layer_start && il <= mem_layer_end) return true;
        return false;
    }

    static bool callback(struct ggml_tensor * t, bool ask, void * ud) {
        auto * self = static_cast<CbEvalSkv *>(ud);
        int il = -1;
        if (!self->parse_l_out(t->name, il)) {
            return false;
        }
        if (ask) {
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t d = self->geom.d;
        const int64_t n_tok = t->ne[1];
        if (self->ent_layer_start >= 0 && il >= self->ent_layer_start && il <= self->ent_layer_end) {
            const int32_t nl = self->ent_layer_end - self->ent_layer_start + 1;
            const int32_t g = il - self->ent_layer_start;
            const int32_t dg = self->geom.d_gate;
            const float sc = 1.0f / std::sqrt((float) nl);
            if ((int64_t) self->q_ent_buf.size() < n_tok * dg) self->q_ent_buf.resize((size_t)(n_tok * dg));
            for (int64_t i = 0; i < n_tok; ++i) {
                const float * row = (const float *)((const char *) t->data + i * t->nb[1]);
                float * out = self->q_ent_buf.data() + i * dg + (int64_t) g * d;
                if (self->normalize_ent) l2_norm(row, out, d, sc);
                else std::memcpy(out, row, (size_t) d * sizeof(float));
            }
        }
        if (self->rel_layer >= 0 && il == self->rel_layer) {
            const int32_t dr = self->geom.d_rel;
            if ((int64_t) self->q_rel_buf.size() < n_tok * dr) self->q_rel_buf.resize((size_t)(n_tok * dr));
            for (int64_t i = 0; i < n_tok; ++i) {
                const float * row = (const float *)((const char *) t->data + i * t->nb[1]);
                std::memcpy(self->q_rel_buf.data() + i * dr, row, (size_t) dr * sizeof(float));
            }
        }
        if (il >= self->mem_layer_start && il <= self->mem_layer_end) {
            const int32_t r = il - self->mem_layer_start;
            for (int64_t i = 0; i < n_tok; ++i) {
                if (n_tok == 1 && r > 0 && !self->b1_active) break;
                float * row = (float *)((char *) t->data + i * t->nb[1]);
                if (self->normalize_mid) l2_norm(row, self->q_mid_buf.data(), d, 1.0f);
                else std::memcpy(self->q_mid_buf.data(), row, (size_t) d * sizeof(float));
                const float * qe = (r == 0 && self->ent_layer_start >= 0) ? (self->q_ent_buf.data() + i * self->geom.d_gate) : nullptr;
                const float * qr = (self->rel_layer >= 0) ? (self->q_rel_buf.data() + i * self->geom.d_rel) : nullptr;
                int32_t nf = 0;
                skv_stats st = {};
                skv_step(self->eng, self->sess, &self->params, qe, qr, self->q_mid_buf.data(),
                         r, 1, row, nullptr, nullptr, &nf, &st, r == 0 ? self->skv_nthreads : 1);
                self->total_steps++;
                self->total_fired += (uint64_t) nf;
                if (n_tok == 1 && r == 0) self->b1_active = (st.n_cand > 0);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        self->total_ns_hook += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        return true;
    }
};
#endif

// ----------------------------------------------------------------------------- CLI args
struct Args {
    std::string mode = "eval-prompts";
    std::string model_path;
    std::string prompts_tsv;
    std::string out_logits;
    std::string out_json;
    std::string shard_path;
    std::string preset = "fast";
    int32_t n_threads = 12;
    int32_t n_ctx = 1024;
    int32_t n_decode = 0;
    int32_t n_gen = 64;
    int32_t n_reps = 3;
    int32_t n_warm = 2;
    int32_t ent_start = 4;
    int32_t ent_end = 4;
    int32_t rel_layer = 5;
    int32_t mem_start = 10;
    int32_t mem_end = 17;
    int32_t skv_threads = 1;
    int32_t skv_mode = 1;      // SIC
    int32_t k_read = 3;
    int32_t route_latest = 0;
    int32_t rel_mode = 2;      // ARGMAX
    float tau = 0.40f;
    float tau_e = 0.53f;
    float tau_c1 = -3.0f;
    float tau_r = 0.50f;
    float tau_ood = 0.50f;
    float rel_margin = 0.0f;
    float res_max = 1.0f;
    float ent_margin = 0.0f;
    bool normalize_ent = true;
    bool normalize_mid = true;
    bool use_cb_eval = false;
    bool attach_then_detach = false;
};

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (k == "--mode") a.mode = need("--mode");
        else if (k == "--model") a.model_path = need("--model");
        else if (k == "--prompts") a.prompts_tsv = need("--prompts");
        else if (k == "--out-logits") a.out_logits = need("--out-logits");
        else if (k == "--out-json") a.out_json = need("--out-json");
        else if (k == "--shard") a.shard_path = need("--shard");
        else if (k == "--preset") a.preset = need("--preset");
        else if (k == "--threads") a.n_threads = std::stoi(need("--threads"));
        else if (k == "--ctx") a.n_ctx = std::stoi(need("--ctx"));
        else if (k == "--n-decode") a.n_decode = std::stoi(need("--n-decode"));
        else if (k == "--n-gen") a.n_gen = std::stoi(need("--n-gen"));
        else if (k == "--n-reps") a.n_reps = std::stoi(need("--n-reps"));
        else if (k == "--n-warm") a.n_warm = std::stoi(need("--n-warm"));
        else if (k == "--ent-start") a.ent_start = std::stoi(need("--ent-start"));
        else if (k == "--ent-end") a.ent_end = std::stoi(need("--ent-end"));
        else if (k == "--rel-layer") a.rel_layer = std::stoi(need("--rel-layer"));
        else if (k == "--mem-start") a.mem_start = std::stoi(need("--mem-start"));
        else if (k == "--mem-end") a.mem_end = std::stoi(need("--mem-end"));
        else if (k == "--skv-threads") a.skv_threads = std::stoi(need("--skv-threads"));
        else if (k == "--skv-mode") a.skv_mode = std::stoi(need("--skv-mode"));
        else if (k == "--k-read") a.k_read = std::stoi(need("--k-read"));
        else if (k == "--route-latest") a.route_latest = std::stoi(need("--route-latest"));
        else if (k == "--rel-mode") a.rel_mode = std::stoi(need("--rel-mode"));
        else if (k == "--tau") a.tau = std::stof(need("--tau"));
        else if (k == "--tau-e") a.tau_e = std::stof(need("--tau-e"));
        else if (k == "--tau-c1") a.tau_c1 = std::stof(need("--tau-c1"));
        else if (k == "--tau-r") a.tau_r = std::stof(need("--tau-r"));
        else if (k == "--tau-ood") a.tau_ood = std::stof(need("--tau-ood"));
        else if (k == "--rel-margin") a.rel_margin = std::stof(need("--rel-margin"));
        else if (k == "--res-max") a.res_max = std::stof(need("--res-max"));
        else if (k == "--ent-margin") a.ent_margin = std::stof(need("--ent-margin"));
        else if (k == "--no-norm-ent") a.normalize_ent = false;
        else if (k == "--no-norm-mid") a.normalize_mid = false;
        else if (k == "--use-cb-eval") a.use_cb_eval = true;
        else if (k == "--attach-then-detach") a.attach_then_detach = true;
        else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            std::exit(1);
        }
    }
    return a;
}

#ifdef LLAMA_USE_SKV
static llama_skv_config make_skv_cfg(const Args & a) {
    llama_skv_config cfg = llama_skv_default_config();
    cfg.shard_path      = a.shard_path.empty() ? nullptr : a.shard_path.c_str();
    cfg.preset          = a.preset.c_str();
    cfg.ent_layer_start = a.ent_start;
    cfg.ent_layer_end   = a.ent_end;
    cfg.rel_layer       = a.rel_layer;
    cfg.mem_layer_start = a.mem_start;
    cfg.mem_layer_end   = a.mem_end;
    cfg.skv_nthreads    = a.skv_threads;
    cfg.mode            = a.skv_mode;
    cfg.k_read          = a.k_read;
    cfg.route_latest    = a.route_latest;
    cfg.rel_mode        = a.rel_mode;
    cfg.tau             = a.tau;
    cfg.tau_e           = a.tau_e;
    cfg.tau_c1          = a.tau_c1;
    cfg.tau_r           = a.tau_r;
    cfg.tau_ood         = a.tau_ood;
    cfg.rel_margin      = a.rel_margin;
    cfg.res_max         = a.res_max;
    cfg.ent_margin      = a.ent_margin;
    cfg.normalize_ent   = a.normalize_ent;
    cfg.normalize_mid   = a.normalize_mid;
    cfg.verify_shard    = true;
    return cfg;
}
#endif

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    Args a = parse_args(argc, argv);
    if (a.model_path.empty() || a.prompts_tsv.empty()) {
        std::fprintf(stderr, "Usage: %s --mode eval-prompts|bench --model <gguf> --prompts <tsv> [...]\n", argv[0]);
        return 1;
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // CPU-ONLY

    llama_model * model = llama_model_load_from_file(a.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model '%s'\n", a.model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) a.n_ctx;
    cparams.n_batch         = 512;
    cparams.n_ubatch        = 512;
    cparams.n_threads       = a.n_threads;
    cparams.n_threads_batch = a.n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

#ifdef LLAMA_USE_SKV
    CbEvalSkv cb_skv;
    if (a.use_cb_eval && !a.shard_path.empty()) {
        llama_skv_config cfg = make_skv_cfg(a);
        if (!cb_skv.init(cfg)) {
            std::fprintf(stderr, "ERROR: failed to init CbEvalSkv\n");
            return 1;
        }
        cparams.cb_eval = CbEvalSkv::callback;
        cparams.cb_eval_user_data = &cb_skv;
    }
#endif

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

#ifdef LLAMA_USE_SKV
    if (!a.use_cb_eval && !a.shard_path.empty()) {
        llama_skv_config cfg = make_skv_cfg(a);
        if (llama_set_adapter_skv(ctx, &cfg) != 0) {
            std::fprintf(stderr, "ERROR: llama_set_adapter_skv failed\n");
            return 1;
        }
        if (a.attach_then_detach) {
            if (llama_set_adapter_skv(ctx, nullptr) != 0) {
                std::fprintf(stderr, "ERROR: llama_set_adapter_skv(nullptr) failed\n");
                return 1;
            }
        }
    }
#else
    if (!a.shard_path.empty()) {
        std::fprintf(stderr, "ERROR: binary built without LLAMA_USE_SKV\n");
        return 1;
    }
#endif

    const auto prompts = load_prompts_tsv(a.prompts_tsv);
    llama_batch batch = llama_batch_init(512, 0, 1);

    if (a.mode == "eval-prompts") {
        const size_t steps_per_prompt = (size_t) (1 + std::max(0, a.n_decode));
        std::vector<float> all_logits;
        all_logits.reserve(prompts.size() * steps_per_prompt * (size_t) n_vocab);

        std::ostringstream js;
        js << std::setprecision(9);
        js << "{\n  \"n_vocab\": " << n_vocab
           << ",\n  \"n_prompts\": " << prompts.size()
           << ",\n  \"n_decode\": " << a.n_decode
           << ",\n  \"prompts\": [\n";

        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            const auto & pr = prompts[pi];
            llama_memory_clear(llama_get_memory(ctx), true);
#ifdef LLAMA_USE_SKV
            if (a.use_cb_eval && cb_skv.sess) {
                skv_session_reset(cb_skv.sess);
                cb_skv.b1_active = false;
            } else {
                llama_skv_reset_session(ctx);
                llama_skv_reset_stats(ctx);
            }
#endif
            // Prefill prompt tokens
            batch.n_tokens = (int32_t) pr.tokens.size();
            for (int32_t i = 0; i < batch.n_tokens; ++i) {
                batch.token[i]     = pr.tokens[i];
                batch.pos[i]       = i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (i == batch.n_tokens - 1) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "ERROR: llama_decode failed on prompt %d\n", pr.id);
                return 1;
            }
            const float * logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
            all_logits.insert(all_logits.end(), logits, logits + n_vocab);

            int32_t top1 = 0;
            float top1_val = logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (logits[v] > top1_val) {
                    top1_val = logits[v];
                    top1 = v;
                }
            }

            int64_t  pf_route_ent = -1, pf_rel_best = -1, pf_rel_open = -1;
            double   pf_route_score = -999.0;
            uint64_t pf_fired = 0, end_fired = 0, end_steps = 0, end_hook_ns = 0;
#ifdef LLAMA_USE_SKV
            llama_skv_stats prefill_st = {};
            if (!a.use_cb_eval) {
                llama_skv_get_stats(ctx, &prefill_st);
                pf_route_ent = prefill_st.last_route_ent;
                pf_route_score = std::isfinite(prefill_st.last_route_score) ? prefill_st.last_route_score : -999.0;
                pf_rel_best = prefill_st.last_rel_best;
                pf_rel_open = prefill_st.last_rel_open;
                pf_fired = prefill_st.total_fired;
            }
#endif
            std::vector<int32_t> gen_tokens;
            gen_tokens.push_back(top1);

            int32_t cur_tok = top1;
            int32_t cur_pos = (int32_t) pr.tokens.size();
            for (int32_t di = 0; di < a.n_decode; ++di) {
                batch.n_tokens     = 1;
                batch.token[0]     = cur_tok;
                batch.pos[0]       = cur_pos++;
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = 1;
                if (llama_decode(ctx, batch) != 0) {
                    std::fprintf(stderr, "ERROR: llama_decode decode step failed on prompt %d\n", pr.id);
                    return 1;
                }
                const float * dlogits = llama_get_logits_ith(ctx, 0);
                all_logits.insert(all_logits.end(), dlogits, dlogits + n_vocab);
                int32_t best = 0;
                float best_v = dlogits[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (dlogits[v] > best_v) {
                        best_v = dlogits[v];
                        best = v;
                    }
                }
                cur_tok = best;
                gen_tokens.push_back(best);
            }

#ifdef LLAMA_USE_SKV
            llama_skv_stats end_st = {};
            if (!a.use_cb_eval) {
                llama_skv_get_stats(ctx, &end_st);
                end_fired = end_st.total_fired;
                end_steps = end_st.total_steps;
                end_hook_ns = end_st.total_ns_hook;
            }
#endif
            js << "    {\"id\": " << pr.id
               << ", \"name\": \"" << pr.name << "\""
               << ", \"n_tokens\": " << pr.tokens.size()
               << ", \"top1\": " << top1
               << ", \"top1_logit\": " << top1_val
               << ", \"gen_tokens\": [";
            for (size_t gi = 0; gi < gen_tokens.size(); ++gi) {
                if (gi) js << ", ";
                js << gen_tokens[gi];
            }
            js << "]"
               << ", \"prefill_route_ent\": " << pf_route_ent
               << ", \"prefill_route_score\": " << pf_route_score
               << ", \"prefill_rel_best\": " << pf_rel_best
               << ", \"prefill_rel_open\": " << pf_rel_open
               << ", \"prefill_fired\": " << pf_fired
               << ", \"total_fired\": " << end_fired
               << ", \"total_steps\": " << end_steps
               << ", \"hook_us\": " << ((double) end_hook_ns / 1e3)
               << "}" << (pi + 1 < prompts.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";

        if (!a.out_logits.empty()) {
            save_f32_bin(a.out_logits, all_logits.data(), all_logits.size());
        }
        if (!a.out_json.empty()) {
            std::ofstream out(a.out_json);
            out << js.str();
        } else {
            std::cout << js.str();
        }
    } else if (a.mode == "bench") {
        // Warmup
        for (int w = 0; w < a.n_warm; ++w) {
            const auto & pr = prompts[w % prompts.size()];
            llama_memory_clear(llama_get_memory(ctx), true);
#ifdef LLAMA_USE_SKV
            if (a.use_cb_eval && cb_skv.sess) { skv_session_reset(cb_skv.sess); cb_skv.b1_active = false; }
            else { llama_skv_reset_session(ctx); }
#endif
            batch.n_tokens = (int32_t) pr.tokens.size();
            for (int32_t i = 0; i < batch.n_tokens; ++i) {
                batch.token[i] = pr.tokens[i]; batch.pos[i] = i;
                batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
                batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
            }
            llama_decode(ctx, batch);
            int32_t cur_pos = (int32_t) pr.tokens.size();
            int32_t cur_tok = pr.tokens.back();
            for (int32_t g = 0; g < 8; ++g) {
                batch.n_tokens = 1; batch.token[0] = cur_tok; batch.pos[0] = cur_pos++;
                batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                llama_decode(ctx, batch);
            }
        }

        // Timed reps
#ifdef LLAMA_USE_SKV
        if (a.use_cb_eval) { cb_skv.total_steps = 0; cb_skv.total_fired = 0; cb_skv.total_ns_hook = 0; }
        else { llama_skv_reset_stats(ctx); }
#endif
        std::vector<double> decode_ms;
        std::vector<double> prefill_ms;
        int64_t total_prefill_toks = 0;
        int64_t total_decode_toks  = 0;
        double total_prefill_s = 0.0;
        double total_decode_s  = 0.0;

        for (int rep = 0; rep < a.n_reps; ++rep) {
            for (size_t pi = 0; pi < prompts.size(); ++pi) {
                const auto & pr = prompts[pi];
                llama_memory_clear(llama_get_memory(ctx), true);
#ifdef LLAMA_USE_SKV
                if (a.use_cb_eval && cb_skv.sess) { skv_session_reset(cb_skv.sess); cb_skv.b1_active = false; }
                else { llama_skv_reset_session(ctx); }
#endif
                batch.n_tokens = (int32_t) pr.tokens.size();
                for (int32_t i = 0; i < batch.n_tokens; ++i) {
                    batch.token[i] = pr.tokens[i]; batch.pos[i] = i;
                    batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
                    batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
                }
                const auto tp0 = std::chrono::steady_clock::now();
                if (llama_decode(ctx, batch) != 0) return 1;
                const auto tp1 = std::chrono::steady_clock::now();
                const double p_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                prefill_ms.push_back(p_ms);
                total_prefill_s += p_ms / 1e3;
                total_prefill_toks += batch.n_tokens;

                const float * logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
                int32_t cur_tok = (int32_t) (std::max_element(logits, logits + n_vocab) - logits);
                int32_t cur_pos = (int32_t) pr.tokens.size();

                for (int32_t g = 0; g < a.n_gen; ++g) {
                    batch.n_tokens = 1; batch.token[0] = cur_tok; batch.pos[0] = cur_pos++;
                    batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                    const auto td0 = std::chrono::steady_clock::now();
                    if (llama_decode(ctx, batch) != 0) return 1;
                    const auto td1 = std::chrono::steady_clock::now();
                    const double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                    decode_ms.push_back(d_ms);
                    total_decode_s += d_ms / 1e3;
                    total_decode_toks++;

                    const float * dl = llama_get_logits_ith(ctx, 0);
                    cur_tok = (int32_t) (std::max_element(dl, dl + n_vocab) - dl);
                }
            }
        }

        uint64_t st_steps = 0, st_fired = 0, st_s1 = 0, st_s2 = 0, st_s3 = 0, st_hook = 0;
#ifdef LLAMA_USE_SKV
        if (a.use_cb_eval) {
            st_steps = cb_skv.total_steps;
            st_fired = cb_skv.total_fired;
            st_hook  = cb_skv.total_ns_hook;
        } else {
            llama_skv_stats s = {};
            llama_skv_get_stats(ctx, &s);
            st_steps = s.total_steps;
            st_fired = s.total_fired;
            st_s1    = s.total_ns_stage1;
            st_s2    = s.total_ns_stage2;
            st_s3    = s.total_ns_stage3;
            st_hook  = s.total_ns_hook;
        }
#endif
        const int64_t total_toks = total_prefill_toks + total_decode_toks;
        std::ostringstream js;
        js << std::setprecision(6) << std::fixed;
        js << "{\n"
           << "  \"model\": \"" << a.model_path << "\",\n"
           << "  \"shard\": \"" << a.shard_path << "\",\n"
           << "  \"hook\": \"" << (a.shard_path.empty() ? "bare" : (a.use_cb_eval ? "cb_eval" : "custom_op")) << "\",\n"
           << "  \"preset\": \"" << a.preset << "\",\n"
           << "  \"n_threads\": " << a.n_threads << ",\n"
           << "  \"skv_threads\": " << a.skv_threads << ",\n"
           << "  \"n_prompts\": " << prompts.size() << ",\n"
           << "  \"n_reps\": " << a.n_reps << ",\n"
           << "  \"n_gen\": " << a.n_gen << ",\n"
           << "  \"total_prefill_tokens\": " << total_prefill_toks << ",\n"
           << "  \"total_decode_tokens\": " << total_decode_toks << ",\n"
           << "  \"prefill_tok_per_s\": " << ((double) total_prefill_toks / total_prefill_s) << ",\n"
           << "  \"decode_tok_per_s\": " << ((double) total_decode_toks / total_decode_s) << ",\n"
           << "  \"decode_ms_mean\": " << (total_decode_s * 1e3 / (double) total_decode_toks) << ",\n"
           << "  \"decode_ms_p50\": " << percentile(decode_ms, 0.50) << ",\n"
           << "  \"decode_ms_p95\": " << percentile(decode_ms, 0.95) << ",\n"
           << "  \"decode_ms_p99\": " << percentile(decode_ms, 0.99) << ",\n"
           << "  \"skv_total_steps\": " << st_steps << ",\n"
           << "  \"skv_total_fired\": " << st_fired << ",\n"
           << "  \"skv_hook_ms_per_tok\": " << ((double) st_hook / 1e6 / (double) std::max<int64_t>(1, total_toks)) << ",\n"
           << "  \"skv_stage1_ms_per_tok\": " << ((double) st_s1 / 1e6 / (double) std::max<int64_t>(1, total_toks)) << ",\n"
           << "  \"skv_stage2_ms_per_tok\": " << ((double) st_s2 / 1e6 / (double) std::max<int64_t>(1, total_toks)) << ",\n"
           << "  \"skv_stage3_ms_per_tok\": " << ((double) st_s3 / 1e6 / (double) std::max<int64_t>(1, total_toks)) << "\n"
           << "}\n";
        if (!a.out_json.empty()) {
            std::ofstream out(a.out_json);
            out << js.str();
        } else {
            std::cout << js.str();
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
