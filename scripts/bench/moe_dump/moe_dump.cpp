// moe_dump.cpp — capture MoE top-k expert selections per decode step (S6, #28).
//
// Standalone tool that links against the UNMODIFIED llama.cpp libraries built
// in the S3/S6 container (no llama.cpp source patches). It registers the
// ggml eval callback (llama_model_params::cb_eval) and records every graph
// tensor named `ffn_moe_topk-<layer>` — the top-k expert selection built by
// llm_graph_context::build_moe_ffn (argsort-top-k output, I32,
// [n_expert_used, n_tokens]) — as JSONL, one line per (step, layer):
//
//   {"step": -1, "tensor": "ffn_moe_topk-0", "n_expert": 8, "n_tokens": 512, "ids": [...]}
//
// step -1 is the prompt batch (all prompt positions in one forward);
// step >= 0 is generated token `step` (greedy argmax). Note that consecutive
// generated tokens only approximate a speculative batch (which verifies draft
// continuations of one prompt); see docs/gfx1151/expert-overlap.md.
//
// ids are token-major: ids[tok*n_expert + k] is expert k selected for token
// tok, matching scripts/bench/expert_overlap.py.
//
// Debug env toggles (not part of the CLI contract):
//   MOE_DUMP_ALL=1     list every tensor name/shape instead of top-k data
//   MOE_DUMP_NO_CB=1   run without registering the callback (baseline)
//
// Build inside the container (see run_dump.sh):
//   g++ -O2 -std=c++17 -I/opt/llama.cpp/include -I/opt/llama.cpp/common \
//       -I/opt/llama.cpp/ggml/include moe_dump.cpp -o moe_dump \
//       -Wl,-rpath,/opt/llama.cpp/build/bin \
//       <build>/bin/libllama.so <build>/bin/libllama-common.so \
//       <build>/bin/libggml.so <build>/bin/libggml-base.so

#include "common.h"
#include "log.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct dump_state {
    std::ofstream out;
    long step = -1;  // -1: prompt batch; >= 0: index of the generated token
    bool dump_all = false;
    std::vector<std::string> seen;  // for dump_all: tensor names already written
};

bool moe_topk_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<dump_state *>(user_data);
    if (ask) {
        return true;  // scheduler asks first; we always want the data
    }
    if (st->dump_all) {
        for (const auto & s : st->seen) {
            if (s == t->name) {
                return true;
            }
        }
        st->seen.push_back(t->name);
        st->out << "{\"step\":" << st->step
                << ",\"tensor\":\"" << t->name << "\""
                << ",\"type\":" << (int) t->type
                << ",\"n_expert\":" << t->ne[0]
                << ",\"n_tokens\":" << t->ne[1]
                << ",\"ne\":[" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3] << "]"
                << ",\"nb\":[" << t->nb[0] << "," << t->nb[1] << "]"
                << ",\"ids\":[]}\n";
        st->out.flush();
        return true;
    }
    if (std::strncmp(t->name, "ffn_moe_topk", 12) != 0) {  // strlen("ffn_moe_topk")
        return true;
    }
    if (t->type != GGML_TYPE_I32) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LOG_WRN("%s : %s has type %s, expected I32 - skipping\n",
                __func__, t->name, ggml_type_name(t->type));
        }
        return true;
    }
    const int64_t n_expert = t->ne[0];
    const int64_t n_tokens = t->ne[1];
    // NOTE: ggml_nbytes() is stride-aware (it sums (ne[i]-1)*nb[i]); topk rows
    // are padded (nb[1] > n_expert*sizeof(int32)), so the raw copy must be
    // sized with ggml_nbytes(), not nelements()*sizeof(int32) — otherwise the
    // backend DMA overflows the destination buffer.
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    const int64_t nb0 = t->nb[0];  // bytes between consecutive experts
    const int64_t nb1 = t->nb[1];  // bytes between consecutive tokens
    st->out << "{\"step\":" << st->step
            << ",\"tensor\":\"" << t->name << "\""
            << ",\"n_expert\":" << n_expert
            << ",\"n_tokens\":" << n_tokens
            << ",\"ids\":[";
    bool first = true;
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        for (int64_t k = 0; k < n_expert; ++k) {
            int32_t id = 0;
            std::memcpy(&id, raw.data() + static_cast<size_t>(k * nb0 + tok * nb1), sizeof(id));
            st->out << (first ? "" : ", ") << id;
            first = false;
        }
    }
    st->out << "]}\n";
    return true;
}

void usage(const char * prog) {
    std::fprintf(stderr,
        "usage: %s -m MODEL.gguf (-p PROMPT | -f PROMPT_FILE) -o OUT.jsonl\n"
        "             [-n N_GEN] [-c N_CTX] [-ngl N] [-s SEED] [--no-gen]\n",
        prog);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt;
    std::string prompt_file;
    std::string out_path;
    int n_gen = 256;
    int n_ctx = 0;  // model default
    int ngl = -1;   // auto (all layers)
    uint32_t seed = 1234;
    bool no_gen = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "moe_dump: %s needs a value\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-m") { model_path = next("-m"); }
        else if (a == "-p") { prompt = next("-p"); }
        else if (a == "-f") { prompt_file = next("-f"); }
        else if (a == "-o") { out_path = next("-o"); }
        else if (a == "-n") { n_gen = std::atoi(next("-n")); }
        else if (a == "-c") { n_ctx = std::atoi(next("-c")); }
        else if (a == "-ngl") { ngl = std::atoi(next("-ngl")); }
        else if (a == "-s") { seed = static_cast<uint32_t>(std::atoi(next("-s"))); }
        else if (a == "--no-gen") { no_gen = true; }
        else {
            std::fprintf(stderr, "moe_dump: unknown argument '%s'\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || out_path.empty() || (prompt.empty() && prompt_file.empty())) {
        usage(argv[0]);
        return 1;
    }
    if (!prompt_file.empty()) {
        std::ifstream f(prompt_file);
        if (!f) {
            std::fprintf(stderr, "moe_dump: cannot read '%s'\n", prompt_file.c_str());
            return 1;
        }
        prompt.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }

    common_init();
    llama_backend_init();

    dump_state st;
    st.dump_all = std::getenv("MOE_DUMP_ALL") != nullptr;
    st.out.open(out_path);
    if (!st.out) {
        std::fprintf(stderr, "moe_dump: cannot open '%s' for writing\n", out_path.c_str());
        return 1;
    }

    common_params params;
    params.model.path = model_path;
    params.n_ctx = n_ctx;
    params.n_gpu_layers = ngl;
    params.sampling.seed = seed;
    // The arg parser normally does this (common_params_parse); without it
    // n_threads stays -1 and ggml_threadpool_new crashes in this build.
    postprocess_cpu_params(params.cpuparams);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);
    llama_numa_init(params.numa);
    params.warmup = false;
    if (!std::getenv("MOE_DUMP_NO_CB")) {
        params.cb_eval = moe_topk_cb;
        params.cb_eval_user_data = &st;
    }

    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s : failed to init\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx, prompt, add_bos, true);
    if (tokens.empty()) {
        LOG_ERR("%s : empty prompt\n", __func__);
        return 1;
    }
    LOG_INF("number of input tokens = %zu\n", tokens.size());

    // Prompt batch: one forward over all prompt positions; the callback fires
    // per ubatch chunk, so a layer may appear on several lines (step -1).
    st.step = -1;
    common_batch prompt_batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, prompt_batch.get())) {
        LOG_ERR("%s : failed to eval prompt\n", __func__);
        return 1;
    }
    st.out.flush();

    if (!no_gen) {
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        int32_t n_past = static_cast<int32_t>(tokens.size());
        for (int i = 0; i < n_gen; ++i) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (logits == nullptr) {
                LOG_ERR("%s : no logits at step %d\n", __func__, i);
                return 1;
            }
            llama_token best = 0;
            float best_v = logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_v) {
                    best_v = logits[v];
                    best = static_cast<llama_token>(v);
                }
            }
            st.step = i;
            common_batch batch(ctx);
            batch.add(best, n_past, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("%s : failed to eval token %d\n", __func__, i);
                return 1;
            }
            n_past++;
            if ((i + 1) % 32 == 0) {
                st.out.flush();
                LOG_INF("generated %d/%d tokens\n", i + 1, n_gen);
            }
        }
    }

    st.out.flush();
    st.out.close();
    LOG_INF("wrote %s\n", out_path.c_str());
    llama_backend_free();
    return 0;
}
