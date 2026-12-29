// skv_cuda_harness.cpp -- Production CUDA + skv-engine v2 evaluation & benchmark harness for Job 33g.
// Compiles cleanly against BOTH stock llama.cpp CUDA (-DSKV_STOCK_BUILD=1) and patched llama.cpp CUDA + skv-engine.

#include "llama.h"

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

#ifdef USE_CUDA_VRAM_QUERY
#include <cuda_runtime_api.h>
#endif

static double query_gpu_vram_used_mb() {
#ifdef USE_CUDA_VRAM_QUERY
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return (double) (total_b - free_b) / (1024.0 * 1024.0);
    }
#endif
    return -1.0;
}

struct PromptItem {
    int id = 0;
    std::string name;
    bool enforce_allow = false;
    std::vector<int64_t> allowed_ents;
    std::vector<llama_token> tokens;
    int resp_start = 0;
};

static std::vector<PromptItem> load_prompts_tsv(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "ERROR: cannot open prompts '%s'\n", path.c_str());
        std::exit(1);
    }
    std::vector<PromptItem> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        size_t start = 0;
        while (true) {
            size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                cols.push_back(line.substr(start));
                break;
            }
            cols.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        if (cols.size() < 4) continue;
        PromptItem p;
        p.id = std::stoi(cols[0]);
        p.name = cols[1];
        if (cols[2] == "-") {
            p.enforce_allow = false;
        } else {
            p.enforce_allow = true;
            if (!cols[2].empty()) {
                std::istringstream as(cols[2]);
                std::string tok;
                while (std::getline(as, tok, ',')) {
                    if (!tok.empty()) p.allowed_ents.push_back(std::stoll(tok));
                }
            }
        }
        {
            std::istringstream ts(cols[3]);
            int32_t t = 0;
            while (ts >> t) p.tokens.push_back((llama_token) t);
        }
        if (cols.size() >= 5 && !cols[4].empty()) {
            p.resp_start = std::stoi(cols[4]);
        }
        if (!p.tokens.empty()) out.push_back(std::move(p));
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

static llama_token argmax_f32(const float * v, int n) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return (llama_token) best;
}

static double kl_div_f32(const float * p_logits, const float * q_logits, int n) {
    double mp = p_logits[0], mq = q_logits[0];
    for (int i = 1; i < n; ++i) {
        if (p_logits[i] > mp) mp = p_logits[i];
        if (q_logits[i] > mq) mq = q_logits[i];
    }
    double sp = 0.0, sq = 0.0;
    for (int i = 0; i < n; ++i) {
        sp += std::exp((double) p_logits[i] - mp);
        sq += std::exp((double) q_logits[i] - mq);
    }
    const double lzp = mp + std::log(sp);
    const double lzq = mq + std::log(sq);
    double kl = 0.0;
    for (int i = 0; i < n; ++i) {
        const double lp = (double) p_logits[i] - lzp;
        const double lq = (double) q_logits[i] - lzq;
        const double p  = std::exp(lp);
        kl += p * (lp - lq);
    }
    return std::max(0.0, kl);
}

static void clear_kv(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
}

static int decode_tokens(llama_context * ctx, const llama_token * toks, int n, int pos0, bool all_logits) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = all_logits ? 1 : ((i == n - 1) ? 1 : 0);
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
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

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

// Hidden-state dumper for unlabeled calibration (dump-hidden mode)
struct HiddenDumper {
    int32_t d = 0;
    int32_t n_layers = 0;
    std::vector<uint8_t> mask;
    std::vector<std::vector<float>> acc; // per layer: flat [total_toks * d]
    std::vector<float> tmp;

    static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
        auto * self = static_cast<HiddenDumper *>(ud);
        if (!t || t->type != GGML_TYPE_F32) return false;
        if (std::strncmp(t->name, "ffn_norm-", 9) != 0) return false;
        const int il = std::atoi(t->name + 9);
        if (il < 0 || il >= self->n_layers || !self->mask[il]) return false;
        if (ask) return true;

        const int64_t nt = t->ne[1];
        const size_t row_bytes = (size_t) self->d * sizeof(float);
        self->tmp.resize((size_t) nt * (size_t) self->d);
        if (t->nb[1] == row_bytes) {
            ggml_backend_tensor_get(t, self->tmp.data(), 0, (size_t) nt * row_bytes);
        } else {
            for (int64_t i = 0; i < nt; ++i) {
                ggml_backend_tensor_get(t, self->tmp.data() + i * self->d, (size_t) i * t->nb[1], row_bytes);
            }
        }
        auto & dst = self->acc[il];
        dst.insert(dst.end(), self->tmp.begin(), self->tmp.end());
        return true;
    }
};

struct CliArgs {
    std::string mode;
    std::string model_path;
    std::string prompts_path;
    std::string out_path;
    std::string logits_path;
    std::string shard_path;
    std::string aux_path;
    std::string recal_path;
    std::string preset = "fast";

    // Second shard for hotswap mode
    std::string shard2_path;
    std::string aux2_path;
    std::string prompts2_path;
    int ent2_start = 7, ent2_end = 9, rel2_layer = -1, mem2_start = 12, mem2_end = 19;
    float tau2 = 0.40f, tau2_e = 0.68132363f;

    int n_gpu_layers = 99;
    int n_ctx = 1024;
    int n_threads = 8;
    int skv_threads = 1;
    int hook_point = 1; // 1 = MLP_IO
    int ent_start = 4, ent_end = 7, rel_layer = 5, mem_start = 12, mem_end = 19;
    int rel_mode = 1; // 1 = INSTANT
    float tau = 0.40f, tau_e = 0.80038321f, tau_r = 0.20f;
    bool decode_lock = true;
    bool attach_detach = false;
    bool verify_shard = true;
    int max_new = 32;
    int n_gen = 4;
    int rounds = 5;
    int n_swaps = 10;
    std::vector<int> stop_tokens = {151645, 151643, 198}; // <|im_end|>, <|endoftext|>, \n
    bool stop_on_nl = true;
    std::string layers_csv = "4,5,6,7,12,13,14,15,16,17,18,19";
};

static CliArgs parse_args(int argc, char ** argv) {
    CliArgs a;
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <mode> [--model ...] ...\n", argv[0]);
        std::exit(1);
    }
    a.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", k.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (k == "--model") a.model_path = next();
        else if (k == "--prompts") a.prompts_path = next();
        else if (k == "--prompts2") a.prompts2_path = next();
        else if (k == "--out") a.out_path = next();
        else if (k == "--logits") a.logits_path = next();
        else if (k == "--shard") a.shard_path = next();
        else if (k == "--aux") a.aux_path = next();
        else if (k == "--recal") a.recal_path = next();
        else if (k == "--preset") a.preset = next();
        else if (k == "--shard2") a.shard2_path = next();
        else if (k == "--aux2") a.aux2_path = next();
        else if (k == "--ngl") a.n_gpu_layers = std::stoi(next());
        else if (k == "--ctx") a.n_ctx = std::stoi(next());
        else if (k == "--threads") a.n_threads = std::stoi(next());
        else if (k == "--skv-threads") a.skv_threads = std::stoi(next());
        else if (k == "--hook-point") a.hook_point = std::stoi(next());
        else if (k == "--ent-start") a.ent_start = std::stoi(next());
        else if (k == "--ent-end") a.ent_end = std::stoi(next());
        else if (k == "--rel-layer") a.rel_layer = std::stoi(next());
        else if (k == "--rel-mode") a.rel_mode = std::stoi(next());
        else if (k == "--mem-start") a.mem_start = std::stoi(next());
        else if (k == "--mem-end") a.mem_end = std::stoi(next());
        else if (k == "--tau") a.tau = std::stof(next());
        else if (k == "--tau-e") a.tau_e = std::stof(next());
        else if (k == "--tau-r") a.tau_r = std::stof(next());
        else if (k == "--tau2-e") a.tau2_e = std::stof(next());
        else if (k == "--decode-lock") a.decode_lock = (std::stoi(next()) != 0);
        else if (k == "--attach-detach") a.attach_detach = true;
        else if (k == "--no-verify") a.verify_shard = false;
        else if (k == "--max-new") a.max_new = std::stoi(next());
        else if (k == "--n-gen") a.n_gen = std::stoi(next());
        else if (k == "--rounds") a.rounds = std::stoi(next());
        else if (k == "--swaps") a.n_swaps = std::stoi(next());
        else if (k == "--no-stop-nl") a.stop_on_nl = false;
        else if (k == "--layers") a.layers_csv = next();
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", k.c_str());
            std::exit(1);
        }
    }
    return a;
}

#ifndef SKV_STOCK_BUILD
static llama_skv_config make_skv_cfg(const CliArgs & a) {
    llama_skv_config cfg = llama_skv_default_config();
    cfg.shard_path         = a.shard_path.empty() ? nullptr : a.shard_path.c_str();
    cfg.aux_path           = a.aux_path.empty() ? nullptr : a.aux_path.c_str();
    cfg.recal_path         = a.recal_path.empty() ? nullptr : a.recal_path.c_str();
    cfg.preset             = a.preset.c_str();
    cfg.hook_point         = a.hook_point;
    cfg.ent_layer_start    = a.ent_start;
    cfg.ent_layer_end      = a.ent_end;
    cfg.rel_layer          = a.rel_layer;
    cfg.mem_layer_start    = a.mem_start;
    cfg.mem_layer_end      = a.mem_end;
    cfg.top_k_entities     = 1;
    cfg.skv_nthreads       = a.skv_threads;
    cfg.mode               = 1; // SIC
    cfg.k_read             = 3;
    cfg.route_mode         = 1; // ROUTE_TOPK
    cfg.route_latest       = 0;
    cfg.rel_mode           = a.rel_mode;
    cfg.tau                = a.tau;
    cfg.tau_e              = a.tau_e;
    cfg.tau_c1             = -3.0f;
    cfg.tau_r              = a.tau_r;
    cfg.normalize_ent      = true;
    cfg.normalize_mid      = true;
    cfg.decode_lock_entity = a.decode_lock;
    cfg.verify_shard       = a.verify_shard;
    return cfg;
}

static llama_skv_config make_skv_cfg2(const CliArgs & a) {
    llama_skv_config cfg = llama_skv_default_config();
    cfg.shard_path         = a.shard2_path.c_str();
    cfg.aux_path           = a.aux2_path.empty() ? nullptr : a.aux2_path.c_str();
    cfg.recal_path         = nullptr;
    cfg.preset             = "exact";
    cfg.hook_point         = 1; // MLP_IO
    cfg.ent_layer_start    = a.ent2_start;
    cfg.ent_layer_end      = a.ent2_end;
    cfg.rel_layer          = a.rel2_layer;
    cfg.mem_layer_start    = a.mem2_start;
    cfg.mem_layer_end      = a.mem2_end;
    cfg.top_k_entities     = 1;
    cfg.skv_nthreads       = a.skv_threads;
    cfg.mode               = 1;
    cfg.k_read             = 3;
    cfg.route_mode         = 1;
    cfg.route_latest       = 0;
    cfg.rel_mode           = 0; // OFF
    cfg.tau                = a.tau2;
    cfg.tau_e              = a.tau2_e;
    cfg.tau_c1             = -3.0f;
    cfg.tau_r              = 0.0f;
    cfg.normalize_ent      = true;
    cfg.normalize_mid      = true;
    cfg.decode_lock_entity = a.decode_lock;
    cfg.verify_shard       = a.verify_shard;
    return cfg;
}
#endif

static std::vector<llama_token> generate_one(
        llama_context * ctx,
        const PromptItem & p,
        int n_vocab,
        int max_new,
        bool stop_on_nl,
        bool use_skv) {
    clear_kv(ctx);
#ifndef SKV_STOCK_BUILD
    if (use_skv) {
        llama_skv_reset_session(ctx);
        if (p.enforce_allow) {
            llama_skv_set_allowed_entities(
                    ctx,
                    p.allowed_ents.empty() ? nullptr : p.allowed_ents.data(),
                    (int32_t) p.allowed_ents.size(),
                    true);
        } else {
            llama_skv_set_allowed_entities(ctx, nullptr, 0, false);
        }
    }
#else
    (void) use_skv;
#endif
    if (decode_tokens(ctx, p.tokens.data(), (int) p.tokens.size(), 0, false) != 0) {
        std::fprintf(stderr, "ERROR: prefill failed on %s\n", p.name.c_str());
        std::exit(1);
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    llama_token next_tok = argmax_f32(logits, n_vocab);
    std::vector<llama_token> gen;
    gen.reserve((size_t) max_new);
    int pos = (int) p.tokens.size();
    for (int step = 0; step < max_new; ++step) {
        if (next_tok == 151645 || next_tok == 151643) {
            break;
        }
        gen.push_back(next_tok);
        if (stop_on_nl && next_tok == 198) {
            break;
        }
        if (step + 1 >= max_new) {
            break;
        }
        if (decode_tokens(ctx, &next_tok, 1, pos++, false) != 0) {
            std::fprintf(stderr, "ERROR: decode failed on %s step %d\n", p.name.c_str(), step);
            std::exit(1);
        }
        logits = llama_get_logits_ith(ctx, -1);
        next_tok = argmax_f32(logits, n_vocab);
    }
    return gen;
}

int main(int argc, char ** argv) {
    CliArgs a = parse_args(argc, argv);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = a.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(a.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model '%s'\n", a.model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd  = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);

    // Special mode: dump-hidden (uses cb_eval directly on context params)
    if (a.mode == "dump-hidden") {
        HiddenDumper dumper;
        dumper.d = n_embd;
        dumper.n_layers = n_layer;
        dumper.mask.assign((size_t) n_layer, 0);
        dumper.acc.resize((size_t) n_layer);
        {
            std::istringstream ls(a.layers_csv);
            std::string tok;
            while (std::getline(ls, tok, ',')) {
                int l = std::stoi(tok);
                if (l >= 0 && l < n_layer) dumper.mask[l] = 1;
            }
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = (uint32_t) a.n_ctx;
        cparams.n_batch         = (uint32_t) a.n_ctx;
        cparams.n_ubatch        = (uint32_t) a.n_ctx;
        cparams.n_threads       = a.n_threads;
        cparams.n_threads_batch = a.n_threads;
        cparams.cb_eval         = HiddenDumper::cb;
        cparams.cb_eval_user_data = &dumper;
        llama_context * ctx = llama_init_from_model(model, cparams);
        auto prompts = load_prompts_tsv(a.prompts_path);
        for (const auto & p : prompts) {
            clear_kv(ctx);
            if (decode_tokens(ctx, p.tokens.data(), (int) p.tokens.size(), 0, false) != 0) {
                std::fprintf(stderr, "ERROR: dump-hidden failed on %s\n", p.name.c_str());
                return 1;
            }
        }
        // Write compact binary: "SKVHID01", d, n_layers, mask[n_layers], then for each masked layer: n_toks (u32), float32[n_toks * d]
        std::ofstream out(a.out_path, std::ios::binary);
        out.write("SKVHID01", 8);
        uint32_t ud = (uint32_t) n_embd, unl = (uint32_t) n_layer;
        out.write(reinterpret_cast<const char *>(&ud), 4);
        out.write(reinterpret_cast<const char *>(&unl), 4);
        out.write(reinterpret_cast<const char *>(dumper.mask.data()), n_layer);
        for (int l = 0; l < n_layer; ++l) {
            if (!dumper.mask[l]) continue;
            uint32_t nt = (uint32_t) (dumper.acc[l].size() / (size_t) n_embd);
            out.write(reinterpret_cast<const char *>(&nt), 4);
            out.write(reinterpret_cast<const char *>(dumper.acc[l].data()),
                      (std::streamsize) (dumper.acc[l].size() * sizeof(float)));
        }
        std::fprintf(stderr, "[dump-hidden] Wrote %s\n", a.out_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) a.n_ctx;
    cparams.n_batch         = (uint32_t) a.n_ctx;
    cparams.n_ubatch        = (uint32_t) a.n_ctx;
    cparams.n_threads       = a.n_threads;
    cparams.n_threads_batch = a.n_threads;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
        return 1;
    }

    const double vram_before_skv_mb = query_gpu_vram_used_mb();
    auto prompts = load_prompts_tsv(a.prompts_path);

    // ------------------------------------------------------------------ mode: parity-logits
    if (a.mode == "parity-logits") {
#ifndef SKV_STOCK_BUILD
        if (a.attach_detach && !a.shard_path.empty()) {
            llama_skv_config cfg = make_skv_cfg(a);
            if (llama_set_adapter_skv(ctx, &cfg) != 0) {
                std::fprintf(stderr, "ERROR: attach failed\n");
                return 1;
            }
            // Run 1 warmup prompt while attached to prove full attach->execute->detach leaves zero trace!
            clear_kv(ctx);
            llama_skv_reset_session(ctx);
            if (prompts[0].enforce_allow) {
                llama_skv_set_allowed_entities(ctx, prompts[0].allowed_ents.data(), (int32_t) prompts[0].allowed_ents.size(), true);
            }
            decode_tokens(ctx, prompts[0].tokens.data(), (int) prompts[0].tokens.size(), 0, false);
            // Now detach completely
            if (llama_set_adapter_skv(ctx, nullptr) != 0) {
                std::fprintf(stderr, "ERROR: detach failed\n");
                return 1;
            }
        }
#endif
        const int steps_per_p = 1 + a.n_gen;
        std::vector<float> all_logits;
        all_logits.reserve((size_t) prompts.size() * (size_t) steps_per_p * (size_t) n_vocab);
        for (const auto & p : prompts) {
            clear_kv(ctx);
            if (decode_tokens(ctx, p.tokens.data(), (int) p.tokens.size(), 0, false) != 0) return 1;
            const float * lg = llama_get_logits_ith(ctx, -1);
            all_logits.insert(all_logits.end(), lg, lg + n_vocab);
            llama_token next_tok = argmax_f32(lg, n_vocab);
            int pos = (int) p.tokens.size();
            for (int g = 0; g < a.n_gen; ++g) {
                if (decode_tokens(ctx, &next_tok, 1, pos++, false) != 0) return 1;
                lg = llama_get_logits_ith(ctx, -1);
                all_logits.insert(all_logits.end(), lg, lg + n_vocab);
                next_tok = argmax_f32(lg, n_vocab);
            }
        }
        save_f32_bin(a.logits_path, all_logits.data(), all_logits.size());
        std::printf("{\"mode\":\"parity-logits\",\"prompts\":%zu,\"steps_per_prompt\":%d,\"n_vocab\":%d,\"floats\":%zu}\n",
                    prompts.size(), steps_per_p, n_vocab, all_logits.size());
    }

    // ------------------------------------------------------------------ mode: eval-gen
    else if (a.mode == "eval-gen") {
        bool use_skv = false;
#ifndef SKV_STOCK_BUILD
        if (!a.shard_path.empty()) {
            llama_skv_config cfg = make_skv_cfg(a);
            if (llama_set_adapter_skv(ctx, &cfg) != 0) {
                std::fprintf(stderr, "ERROR: llama_set_adapter_skv failed\n");
                return 1;
            }
            use_skv = true;
        }
#endif
        std::ofstream out(a.out_path);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompts.size(); ++i) {
#ifndef SKV_STOCK_BUILD
            if (use_skv) llama_skv_reset_stats(ctx);
#endif
            auto gen = generate_one(ctx, prompts[i], n_vocab, a.max_new, a.stop_on_nl, use_skv);
            int64_t route_ent = -1, rel_best = -1, rel_open = -1;
            double route_score = -1e9;
            uint64_t total_fired = 0, d2h = 0, h2d = 0, skips = 0, syncs = 0;
#ifndef SKV_STOCK_BUILD
            if (use_skv) {
                llama_skv_stats st = {};
                llama_skv_get_stats(ctx, &st);
                route_ent   = st.last_route_ent;
                route_score = std::isfinite(st.last_route_score) ? st.last_route_score : -1e9;
                rel_best    = st.last_rel_best;
                rel_open    = st.last_rel_open;
                total_fired = st.total_fired;
                d2h         = st.total_bytes_d2h;
                h2d         = st.total_bytes_h2d;
                skips       = st.total_cb_skips;
                syncs       = st.total_cb_syncs;
            }
#endif
            out << "{\"id\":" << prompts[i].id
                << ",\"name\":\"" << json_escape(prompts[i].name) << "\""
                << ",\"gen_ids\":[";
            for (size_t k = 0; k < gen.size(); ++k) {
                if (k) out << ",";
                out << gen[k];
            }
            out << "],\"route_ent\":" << route_ent
                << ",\"route_score\":" << std::fixed << std::setprecision(5) << route_score
                << ",\"rel_best\":" << rel_best
                << ",\"rel_open\":" << rel_open
                << ",\"total_fired\":" << total_fired
                << ",\"bytes_d2h\":" << d2h
                << ",\"bytes_h2d\":" << h2d
                << ",\"cb_skips\":" << skips
                << ",\"cb_syncs\":" << syncs << "}\n";
            if ((i + 1) % 50 == 0 || i + 1 == prompts.size()) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[eval-gen] %zu/%zu (%.1fs)\n", i + 1, prompts.size(), sec);
            }
        }
    }

    // ------------------------------------------------------------------ mode: eval-kl
    else if (a.mode == "eval-kl") {
#ifdef SKV_STOCK_BUILD
        std::fprintf(stderr, "ERROR: eval-kl requires SKV build\n");
        return 1;
#else
        llama_skv_config cfg = make_skv_cfg(a);
        llama_skv_shard * sh = llama_skv_shard_load(model, &cfg);
        if (!sh) {
            std::fprintf(stderr, "ERROR: shard load failed\n");
            return 1;
        }
        double sum_kl = 0.0, max_kl = 0.0, max_abs_diff = 0.0;
        uint64_t n_eval_toks = 0, total_fired = 0, total_d2h = 0, total_h2d = 0, total_skips = 0;

        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto & p = prompts[i];
            const int nt = (int) p.tokens.size();
            const int rs = std::max(0, std::min(p.resp_start, nt - 1));

            // 1. Detached (stock) pass
            llama_set_adapter_skv_shard(ctx, nullptr);
            clear_kv(ctx);
            if (decode_tokens(ctx, p.tokens.data(), nt, 0, true) != 0) return 1;
            std::vector<float> base_logits((size_t) (nt - rs) * (size_t) n_vocab);
            for (int t = rs; t < nt; ++t) {
                const float * lg = llama_get_logits_ith(ctx, t);
                std::memcpy(base_logits.data() + (size_t) (t - rs) * (size_t) n_vocab, lg, (size_t) n_vocab * sizeof(float));
            }

            // 2. SKV-attached pass
            llama_set_adapter_skv_shard(ctx, sh);
            llama_skv_reset_session(ctx);
            llama_skv_reset_stats(ctx);
            if (p.enforce_allow) {
                llama_skv_set_allowed_entities(
                        ctx,
                        p.allowed_ents.empty() ? nullptr : p.allowed_ents.data(),
                        (int32_t) p.allowed_ents.size(),
                        true);
            }
            clear_kv(ctx);
            if (decode_tokens(ctx, p.tokens.data(), nt, 0, true) != 0) return 1;
            for (int t = rs; t < nt; ++t) {
                const float * lg_skv = llama_get_logits_ith(ctx, t);
                const float * lg_base = base_logits.data() + (size_t) (t - rs) * (size_t) n_vocab;
                const double kl = kl_div_f32(lg_base, lg_skv, n_vocab);
                sum_kl += kl;
                if (kl > max_kl) max_kl = kl;
                for (int v = 0; v < n_vocab; ++v) {
                    const double d = std::abs((double) lg_base[v] - (double) lg_skv[v]);
                    if (d > max_abs_diff) max_abs_diff = d;
                }
                n_eval_toks++;
            }
            llama_skv_stats st = {};
            llama_skv_get_stats(ctx, &st);
            total_fired += st.total_fired;
            total_d2h   += st.total_bytes_d2h;
            total_h2d   += st.total_bytes_h2d;
            total_skips += st.total_cb_skips;
        }
        llama_set_adapter_skv_shard(ctx, nullptr);
        llama_skv_shard_free(sh);

        const double mean_kl = n_eval_toks ? (sum_kl / (double) n_eval_toks) : 0.0;
        std::ofstream out(a.out_path);
        out << std::fixed << std::setprecision(9)
            << "{\"prompts\":" << prompts.size()
            << ",\"eval_tokens\":" << n_eval_toks
            << ",\"mean_kl\":" << mean_kl
            << ",\"max_kl\":" << max_kl
            << ",\"max_abs_logit_diff\":" << max_abs_diff
            << ",\"total_fired\":" << total_fired
            << ",\"total_bytes_d2h\":" << total_d2h
            << ",\"total_bytes_h2d\":" << total_h2d
            << ",\"total_cb_skips\":" << total_skips << "}\n";
        std::fprintf(stderr, "[eval-kl] mean_kl=%.9f max_abs=%.6f fired=%llu d2h=%llu\n",
                     mean_kl, max_abs_diff, (unsigned long long) total_fired, (unsigned long long) total_d2h);
#endif
    }

    // ------------------------------------------------------------------ mode: bench-gpu
    else if (a.mode == "bench-gpu") {
        // Measure BOTH stock (detached) and SKV-attached in 5 alternating rounds on the SAME model/context
        // OR if SKV_STOCK_BUILD / no shard, measure pure stock build!
        const bool has_skv_shard = (!a.shard_path.empty());

        // First warm up bare model (allocates llama.cpp's own cuBLAS workspace & CUDA graphs BEFORE SKV is ever touched!)
        for (int w = 0; w < 2; ++w) {
            clear_kv(ctx);
            decode_tokens(ctx, prompts[w].tokens.data(), (int) prompts[w].tokens.size(), 0, false);
            llama_token tok0 = 100;
            for (int s = 0; s < 8; ++s) decode_tokens(ctx, &tok0, 1, (int) prompts[w].tokens.size() + s, false);
        }
        const double vram_bare_steady_mb = query_gpu_vram_used_mb();

#ifndef SKV_STOCK_BUILD
        llama_skv_shard * sh = nullptr;
        double vram_after_skv_mb = vram_bare_steady_mb;
        if (has_skv_shard) {
            llama_skv_config cfg = make_skv_cfg(a);
            sh = llama_skv_shard_load(model, &cfg);
            if (!sh) {
                std::fprintf(stderr, "ERROR: shard load failed in bench-gpu\n");
                return 1;
            }
            if (llama_set_adapter_skv_shard(ctx, sh) != 0) {
                std::fprintf(stderr, "ERROR: attach failed\n");
                return 1;
            }
            vram_after_skv_mb = query_gpu_vram_used_mb();
        }
#else
        double vram_after_skv_mb = vram_bare_steady_mb;
#endif

        auto run_one_round = [&](bool use_skv,
                                 double & chat_toks_s, double & qa_toks_s, double & all_toks_s,
                                 double & chat_ms_tok, double & qa_ms_tok, double & all_ms_tok,
                                 uint64_t & chat_d2h, uint64_t & chat_h2d, uint64_t & chat_skips,
                                 uint64_t & qa_d2h, uint64_t & qa_h2d, uint64_t & qa_fired,
                                 uint64_t & qa_hook_ns) {
#ifndef SKV_STOCK_BUILD
            if (has_skv_shard) {
                llama_set_adapter_skv_shard(ctx, use_skv ? sh : nullptr);
            }
#endif
            double chat_sec = 0.0, qa_sec = 0.0;
            int chat_nt = 0, qa_nt = 0;
            chat_d2h = chat_h2d = chat_skips = 0;
            qa_d2h = qa_h2d = qa_fired = qa_hook_ns = 0;

            for (const auto & p : prompts) {
                const bool is_chat = (p.name.rfind("bchat_", 0) == 0);
                clear_kv(ctx);
#ifndef SKV_STOCK_BUILD
                if (use_skv) {
                    llama_skv_reset_session(ctx);
                    llama_skv_reset_stats(ctx);
                    if (p.enforce_allow) {
                        llama_skv_set_allowed_entities(
                                ctx,
                                p.allowed_ents.empty() ? nullptr : p.allowed_ents.data(),
                                (int32_t) p.allowed_ents.size(),
                                true);
                    }
                }
#endif
                // Prefill
                if (decode_tokens(ctx, p.tokens.data(), (int) p.tokens.size(), 0, false) != 0) std::exit(1);
                const float * lg = llama_get_logits_ith(ctx, -1);
                llama_token next_tok = argmax_f32(lg, n_vocab);
                int pos = (int) p.tokens.size();

#ifndef SKV_STOCK_BUILD
                if (use_skv) llama_skv_reset_stats(ctx); // measure decode-only bytes/hook time
#endif
                // Timed fixed 64-token batch-1 decode (do not stop early so token count is exact!)
                const auto td0 = std::chrono::steady_clock::now();
                for (int step = 0; step < a.max_new; ++step) {
                    if (decode_tokens(ctx, &next_tok, 1, pos++, false) != 0) std::exit(1);
                    lg = llama_get_logits_ith(ctx, -1);
                    next_tok = argmax_f32(lg, n_vocab);
                }
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

                if (is_chat) {
                    chat_sec += dt;
                    chat_nt += a.max_new;
                } else {
                    qa_sec += dt;
                    qa_nt += a.max_new;
                }
#ifndef SKV_STOCK_BUILD
                if (use_skv) {
                    llama_skv_stats st = {};
                    llama_skv_get_stats(ctx, &st);
                    if (is_chat) {
                        chat_d2h   += st.total_bytes_d2h;
                        chat_h2d   += st.total_bytes_h2d;
                        chat_skips += st.total_cb_skips;
                    } else {
                        qa_d2h     += st.total_bytes_d2h;
                        qa_h2d     += st.total_bytes_h2d;
                        qa_fired   += st.total_fired;
                        qa_hook_ns += st.total_ns_hook;
                    }
                }
#endif
            }
            const double all_sec = chat_sec + qa_sec;
            const int all_nt = chat_nt + qa_nt;
            chat_toks_s = chat_nt / std::max(chat_sec, 1e-9);
            qa_toks_s   = qa_nt / std::max(qa_sec, 1e-9);
            all_toks_s  = all_nt / std::max(all_sec, 1e-9);
            chat_ms_tok = 1000.0 * chat_sec / std::max(1, chat_nt);
            qa_ms_tok   = 1000.0 * qa_sec / std::max(1, qa_nt);
            all_ms_tok  = 1000.0 * all_sec / std::max(1, all_nt);
        };

        double vram_peak_skv_mb = query_gpu_vram_used_mb();

        std::vector<double> b_chat_tps, b_qa_tps, b_all_tps;
        std::vector<double> s_chat_tps, s_qa_tps, s_all_tps;
        uint64_t tot_chat_d2h = 0, tot_chat_h2d = 0, tot_chat_skips = 0;
        uint64_t tot_qa_d2h = 0, tot_qa_h2d = 0, tot_qa_fired = 0, tot_qa_hook_ns = 0;

        for (int r = 0; r < a.rounds; ++r) {
            double ct, qt, at, cm, qm, am;
            uint64_t cd2, ch2, csk, qd2, qh2, qf, qhn;
            // Alternate order across rounds to cancel thermal drift
            if (has_skv_shard) {
                if (r % 2 == 0) {
                    run_one_round(false, ct, qt, at, cm, qm, am, cd2, ch2, csk, qd2, qh2, qf, qhn);
                    b_chat_tps.push_back(ct); b_qa_tps.push_back(qt); b_all_tps.push_back(at);
                    run_one_round(true, ct, qt, at, cm, qm, am, cd2, ch2, csk, qd2, qh2, qf, qhn);
                    s_chat_tps.push_back(ct); s_qa_tps.push_back(qt); s_all_tps.push_back(at);
                    tot_chat_d2h += cd2; tot_chat_h2d += ch2; tot_chat_skips += csk;
                    tot_qa_d2h += qd2; tot_qa_h2d += qh2; tot_qa_fired += qf; tot_qa_hook_ns += qhn;
                } else {
                    run_one_round(true, ct, qt, at, cm, qm, am, cd2, ch2, csk, qd2, qh2, qf, qhn);
                    s_chat_tps.push_back(ct); s_qa_tps.push_back(qt); s_all_tps.push_back(at);
                    tot_chat_d2h += cd2; tot_chat_h2d += ch2; tot_chat_skips += csk;
                    tot_qa_d2h += qd2; tot_qa_h2d += qh2; tot_qa_fired += qf; tot_qa_hook_ns += qhn;
                    run_one_round(false, ct, qt, at, cm, qm, am, cd2, ch2, csk, qd2, qh2, qf, qhn);
                    b_chat_tps.push_back(ct); b_qa_tps.push_back(qt); b_all_tps.push_back(at);
                }
                vram_peak_skv_mb = std::max(vram_peak_skv_mb, query_gpu_vram_used_mb());
            } else {
                run_one_round(false, ct, qt, at, cm, qm, am, cd2, ch2, csk, qd2, qh2, qf, qhn);
                b_chat_tps.push_back(ct); b_qa_tps.push_back(qt); b_all_tps.push_back(at);
                vram_peak_skv_mb = std::max(vram_peak_skv_mb, query_gpu_vram_used_mb());
            }
            std::fprintf(stderr, "[bench-gpu] round %d/%d done\n", r + 1, a.rounds);
        }

#ifndef SKV_STOCK_BUILD
        if (sh) {
            llama_set_adapter_skv_shard(ctx, nullptr);
            llama_skv_shard_free(sh);
        }
#endif
        const double b_chat_med = percentile(b_chat_tps, 0.5);
        const double b_qa_med   = percentile(b_qa_tps, 0.5);
        const double b_all_med  = percentile(b_all_tps, 0.5);
        const double s_chat_med = has_skv_shard ? percentile(s_chat_tps, 0.5) : 0.0;
        const double s_qa_med   = has_skv_shard ? percentile(s_qa_tps, 0.5) : 0.0;
        const double s_all_med  = has_skv_shard ? percentile(s_all_tps, 0.5) : 0.0;

        std::ofstream out(a.out_path);
        out << std::fixed << std::setprecision(4)
            << "{\n"
            << "  \"has_skv\": " << (has_skv_shard ? "true" : "false") << ",\n"
            << "  \"rounds\": " << a.rounds << ",\n"
            << "  \"tokens_per_prompt\": " << a.max_new << ",\n"
            << "  \"vram_before_skv_mb\": " << vram_bare_steady_mb << ",\n"
            << "  \"vram_after_skv_mb\": " << vram_after_skv_mb << ",\n"
            << "  \"vram_peak_skv_mb\": " << vram_peak_skv_mb << ",\n"
            << "  \"vram_delta_mb\": " << (vram_peak_skv_mb - vram_bare_steady_mb) << ",\n"
            << "  \"bare_chat_toks_s\": " << b_chat_med << ",\n"
            << "  \"bare_qa_toks_s\": " << b_qa_med << ",\n"
            << "  \"bare_all_toks_s\": " << b_all_med << ",\n"
            << "  \"skv_chat_toks_s\": " << s_chat_med << ",\n"
            << "  \"skv_qa_toks_s\": " << s_qa_med << ",\n"
            << "  \"skv_all_toks_s\": " << s_all_med << ",\n"
            << "  \"chat_speed_ratio\": " << (has_skv_shard ? (s_chat_med / std::max(b_chat_med, 1e-9)) : 1.0) << ",\n"
            << "  \"qa_speed_ratio\": " << (has_skv_shard ? (s_qa_med / std::max(b_qa_med, 1e-9)) : 1.0) << ",\n"
            << "  \"all_speed_ratio\": " << (has_skv_shard ? (s_all_med / std::max(b_all_med, 1e-9)) : 1.0) << ",\n"
            << "  \"chat_overhead_x\": " << (has_skv_shard ? (b_chat_med / std::max(s_chat_med, 1e-9)) : 1.0) << ",\n"
            << "  \"all_overhead_x\": " << (has_skv_shard ? (b_all_med / std::max(s_all_med, 1e-9)) : 1.0) << ",\n"
            << "  \"chat_decode_bytes_d2h\": " << tot_chat_d2h << ",\n"
            << "  \"chat_decode_bytes_h2d\": " << tot_chat_h2d << ",\n"
            << "  \"chat_decode_cb_skips\": " << tot_chat_skips << ",\n"
            << "  \"qa_decode_bytes_d2h\": " << tot_qa_d2h << ",\n"
            << "  \"qa_decode_bytes_h2d\": " << tot_qa_h2d << ",\n"
            << "  \"qa_decode_fired\": " << tot_qa_fired << ",\n"
            << "  \"qa_decode_hook_us_per_tok\": "
            << (has_skv_shard ? ((double) tot_qa_hook_ns / 1000.0 / (double) (a.rounds * 10 * a.max_new)) : 0.0) << "\n"
            << "}\n";
    }

    // ------------------------------------------------------------------ mode: bench-hotswap
    else if (a.mode == "bench-hotswap") {
#ifdef SKV_STOCK_BUILD
        std::fprintf(stderr, "ERROR: bench-hotswap requires SKV build\n");
        return 1;
#else
        auto prompts_2k   = load_prompts_tsv(a.prompts_path);
        auto prompts_code = load_prompts_tsv(a.prompts2_path);

        llama_skv_config cfg1 = make_skv_cfg(a);
        llama_skv_config cfg2 = make_skv_cfg2(a);

        const auto tl1_0 = std::chrono::steady_clock::now();
        llama_skv_shard * sh1 = llama_skv_shard_load(model, &cfg1);
        const double load1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl1_0).count();
        const auto tl2_0 = std::chrono::steady_clock::now();
        llama_skv_shard * sh2 = llama_skv_shard_load(model, &cfg2);
        const double load2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl2_0).count();
        if (!sh1 || !sh2) {
            std::fprintf(stderr, "ERROR: hotswap shard load failed\n");
            return 1;
        }

        // Measure 10 full live hot-swap cycles (bank2k -> code_api -> detached) on running GPU context!
        std::vector<double> swap_to_2k_ms, swap_to_code_ms, swap_to_detach_ms;
        for (int s = 0; s < a.n_swaps; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            llama_set_adapter_skv_shard(ctx, sh1);
            swap_to_2k_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            t0 = std::chrono::steady_clock::now();
            llama_set_adapter_skv_shard(ctx, sh2);
            swap_to_code_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

            t0 = std::chrono::steady_clock::now();
            llama_set_adapter_skv_shard(ctx, nullptr);
            swap_to_detach_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }

        // Now evaluate ALL 20 prompts (10 bank2k + 10 code_api) under 3 live states:
        //   1. bank2k attached
        //   2. hot-swapped -> code_api attached
        //   3. hot-swapped -> detached
        auto eval_state = [&](llama_skv_shard * sh, const std::vector<PromptItem> & ps, bool is_skv,
                              std::vector<std::vector<llama_token>> & out_gens,
                              std::vector<uint64_t> & out_fired) {
            llama_set_adapter_skv_shard(ctx, sh);
            out_gens.clear();
            out_fired.clear();
            for (size_t i = 0; i < ps.size(); ++i) {
                if (is_skv) llama_skv_reset_stats(ctx);
                const bool is_code_prompt = (i >= 10);
                auto gen = generate_one(ctx, ps[i], n_vocab, is_code_prompt ? 64 : 32, !is_code_prompt, is_skv);
                out_gens.push_back(std::move(gen));
                uint64_t f = 0;
                if (is_skv) {
                    llama_skv_stats st = {};
                    llama_skv_get_stats(ctx, &st);
                    f = st.total_fired;
                }
                out_fired.push_back(f);
            }
        };

        std::vector<std::vector<llama_token>> g_det, g_2k, g_code;
        std::vector<uint64_t> f_det, f_2k, f_code;
        eval_state(nullptr, prompts_2k, false, g_det, f_det);
        eval_state(sh1,     prompts_2k, true,  g_2k,  f_2k);
        eval_state(sh2,     prompts_code, true, g_code, f_code);
        // Verify detach AFTER both shards matches initial detach byte-for-byte!
        std::vector<std::vector<llama_token>> g_det2;
        std::vector<uint64_t> f_det2;
        eval_state(nullptr, prompts_2k, false, g_det2, f_det2);
        int detach_exact_matches = 0;
        for (size_t i = 0; i < g_det.size(); ++i) {
            if (g_det[i] == g_det2[i]) detach_exact_matches++;
        }

        llama_set_adapter_skv_shard(ctx, nullptr);
        llama_skv_shard_free(sh1);
        llama_skv_shard_free(sh2);

        auto write_vec2d = [](std::ofstream & o, const std::vector<std::vector<llama_token>> & v) {
            o << "[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) o << ",";
                o << "[";
                for (size_t j = 0; j < v[i].size(); ++j) {
                    if (j) o << ",";
                    o << v[i][j];
                }
                o << "]";
            }
            o << "]";
        };
        auto write_u64 = [](std::ofstream & o, const std::vector<uint64_t> & v) {
            o << "[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) o << ",";
                o << v[i];
            }
            o << "]";
        };

        std::ofstream out(a.out_path);
        out << std::fixed << std::setprecision(5)
            << "{\n"
            << "  \"n_swaps\": " << a.n_swaps << ",\n"
            << "  \"cold_load_bank2k_ms\": " << load1_ms << ",\n"
            << "  \"cold_load_codeapi_ms\": " << load2_ms << ",\n"
            << "  \"swap_to_bank2k_p50_ms\": " << percentile(swap_to_2k_ms, 0.5) << ",\n"
            << "  \"swap_to_bank2k_max_ms\": " << percentile(swap_to_2k_ms, 1.0) << ",\n"
            << "  \"swap_to_codeapi_p50_ms\": " << percentile(swap_to_code_ms, 0.5) << ",\n"
            << "  \"swap_to_codeapi_max_ms\": " << percentile(swap_to_code_ms, 1.0) << ",\n"
            << "  \"swap_to_detach_p50_ms\": " << percentile(swap_to_detach_ms, 0.5) << ",\n"
            << "  \"swap_to_detach_max_ms\": " << percentile(swap_to_detach_ms, 1.0) << ",\n"
            << "  \"detach_post_swap_exact_matches\": " << detach_exact_matches << ",\n"
            << "  \"total_prompts\": " << g_det.size() << ",\n"
            << "  \"fired_bank2k\": "; write_u64(out, f_2k); out << ",\n"
            << "  \"fired_codeapi\": "; write_u64(out, f_code); out << ",\n"
            << "  \"gen_detached\": "; write_vec2d(out, g_det); out << ",\n"
            << "  \"gen_bank2k\": "; write_vec2d(out, g_2k); out << ",\n"
            << "  \"gen_codeapi\": "; write_vec2d(out, g_code); out << "\n"
            << "}\n";
#endif
    }

    // ------------------------------------------------------------------ mode: eval-o2-scores
    // Evaluates 32e2's frozen 1-token O2 micro-verifier (logit[9454 'Yes'] - logit[2753 'No'])
    // on triggered prompts using the exact same GGUF model (SKV detached during verification).
    else if (a.mode == "eval-o2-scores") {
        std::ofstream out(a.out_path);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompts.size(); ++i) {
            clear_kv(ctx);
            if (decode_tokens(ctx, prompts[i].tokens.data(), (int) prompts[i].tokens.size(), 0, false) != 0) {
                std::fprintf(stderr, "ERROR: eval-o2-scores failed on %s\n", prompts[i].name.c_str());
                return 1;
            }
            const float * lg = llama_get_logits_ith(ctx, -1);
            const float yes_lg = lg[9454];
            const float no_lg  = lg[2753];
            const float margin = yes_lg - no_lg;
            out << "{\"id\":" << prompts[i].id
                << ",\"name\":\"" << json_escape(prompts[i].name) << "\""
                << ",\"yes_logit\":" << std::fixed << std::setprecision(5) << yes_lg
                << ",\"no_logit\":" << no_lg
                << ",\"margin\":" << margin << "}\n";
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[eval-o2-scores] %zu prompts in %.2fs (%.2f ms/prompt)\n",
                     prompts.size(), sec, 1000.0 * sec / std::max<size_t>(1, prompts.size()));
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", a.mode.c_str());
        return 1;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
