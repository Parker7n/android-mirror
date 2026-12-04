// Clout JNI bridge over llama.cpp. One model + one context, prefix-reusing KV cache, on-disk prompt cache.
#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <string>
#include <vector>
#include <cstring>
#include "llama.h"

#define TAG "CloutJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {
struct Engine {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    std::vector<llama_token> cached;   // tokens currently in the KV cache (seq 0)
    int nCtx = 0;
    int nBatch = 512;
    int lastPromptTokens = 0;
    int lastReusedTokens = 0;
    std::atomic<bool> cancel{false};
};

size_t validUtf8Prefix(const std::string &s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char) s[i];
        size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > n) break;
        i += len;
    }
    return i;
}

std::string tokenToPiece(const llama_vocab *v, llama_token t) {
    char buf[256];
    int n = llama_token_to_piece(v, t, buf, sizeof(buf), 0, false);
    if (n < 0) return std::string();
    return std::string(buf, (size_t) n);
}

// Tokenize and bring the KV cache in line with the prompt, reusing the shared prefix.
// Returns 0 ok, -2 tokenize failed, -3 too long, -4 decode failed, 1 cancelled.
int prefill(Engine *e, const std::string &prompt, int reserve) {
    std::vector<llama_token> toks(prompt.size() + 16);
    int n = llama_tokenize(e->vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), false, true);
    if (n < 0) {
        toks.resize((size_t) -n);
        n = llama_tokenize(e->vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), false, true);
    }
    if (n <= 0) return -2;
    toks.resize((size_t) n);
    if (n + reserve > e->nCtx) return -3;

    size_t common = 0;
    while (common < e->cached.size() && common < toks.size() && e->cached[common] == toks[common]) common++;
    if (common == toks.size()) common--;   // always decode at least one token to get logits
    e->lastPromptTokens = n;
    e->lastReusedTokens = (int) common;
    llama_memory_t mem = llama_get_memory(e->ctx);
    if (!llama_memory_seq_rm(mem, 0, (llama_pos) common, -1)) {
        llama_memory_clear(mem, true);
        common = 0;
        e->lastReusedTokens = 0;
    }
    e->cached.resize(common);

    for (size_t i = common; i < toks.size(); i += (size_t) e->nBatch) {
        int cnt = (int) std::min((size_t) e->nBatch, toks.size() - i);
        llama_batch b = llama_batch_get_one(&toks[i], cnt);
        if (llama_decode(e->ctx, b) != 0) {
            llama_memory_clear(mem, true);
            e->cached.clear();
            return -4;
        }
        for (int k = 0; k < cnt; k++) e->cached.push_back(toks[i + (size_t) k]);
        if (e->cancel) return 1;
    }
    return 0;
}
}  // namespace

extern "C" {
JNIEXPORT jlong JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeLoad(JNIEnv *env, jobject, jstring jpath, jint nCtx,
                                                       jint nThreads, jboolean lazy) {
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;                  // pages weights in on demand
    mp.lazy_mode = lazy ? LLAMA_LAZY_MODE_AUTO : LLAMA_LAZY_MODE_OFF;
    llama_model *model = llama_model_load_from_file(path, mp);
    env->ReleaseStringUTFChars(jpath, path);
    if (!model) { LOGE("model load failed"); return 0; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) nCtx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = nThreads;
    cp.n_threads_batch = nThreads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { LOGE("context init failed"); llama_model_free(model); return 0; }

    auto *e = new Engine();
    e->model = model;
    e->ctx = ctx;
    e->vocab = llama_model_get_vocab(model);
    e->nCtx = (int) llama_n_ctx(ctx);
    e->nBatch = (int) cp.n_batch;
    LOGI("loaded: n_ctx=%d threads=%d", e->nCtx, nThreads);
    return (jlong) e;
}

JNIEXPORT void JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeCancel(JNIEnv *, jobject, jlong h) {
    if (h) ((Engine *) h)->cancel = true;
}

JNIEXPORT void JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeResetCache(JNIEnv *, jobject, jlong h) {
    auto *e = (Engine *) h;
    if (!e) return;
    llama_memory_clear(llama_get_memory(e->ctx), true);
    e->cached.clear();
}

JNIEXPORT void JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeFree(JNIEnv *, jobject, jlong h) {
    auto *e = (Engine *) h;
    if (!e) return;
    llama_free(e->ctx);
    llama_model_free(e->model);
    delete e;
}

// Packed stats of the last prompt: (promptTokens << 32) | reusedTokens
JNIEXPORT jlong JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeLastReuse(JNIEnv *, jobject, jlong h) {
    auto *e = (Engine *) h;
    if (!e) return 0;
    return ((jlong) e->lastPromptTokens << 32) | (jlong) (unsigned) e->lastReusedTokens;
}

// Process a prompt without generating (used to pre-compute the fixed system prompt). Returns prompt tokens or negative error.
JNIEXPORT jint JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativePrefill(JNIEnv *env, jobject, jlong h, jstring jprompt) {
    auto *e = (Engine *) h;
    if (!e) return -1;
    e->cancel = false;
    const char *p = env->GetStringUTFChars(jprompt, nullptr);
    std::string prompt(p);
    env->ReleaseStringUTFChars(jprompt, p);
    int r = prefill(e, prompt, 16);
    return r < 0 ? r : (jint) e->cached.size();
}

// Save the current KV cache plus its tokens to a file so the next app start can skip prompt processing.
JNIEXPORT jboolean JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeSaveState(JNIEnv *env, jobject, jlong h, jstring jpath) {
    auto *e = (Engine *) h;
    if (!e || e->cached.empty()) return JNI_FALSE;
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    size_t n = llama_state_seq_save_file(e->ctx, path, 0, e->cached.data(), e->cached.size());
    env->ReleaseStringUTFChars(jpath, path);
    return n > 0 ? JNI_TRUE : JNI_FALSE;
}

// Restore a saved KV cache. Returns restored token count, or 0 when nothing could be loaded.
JNIEXPORT jint JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeLoadState(JNIEnv *env, jobject, jlong h, jstring jpath) {
    auto *e = (Engine *) h;
    if (!e) return 0;
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    std::vector<llama_token> toks((size_t) e->nCtx);
    size_t count = 0;
    llama_memory_clear(llama_get_memory(e->ctx), true);
    size_t r = llama_state_seq_load_file(e->ctx, path, 0, toks.data(), toks.size(), &count);
    env->ReleaseStringUTFChars(jpath, path);
    if (r == 0 || count == 0) {
        llama_memory_clear(llama_get_memory(e->ctx), true);
        e->cached.clear();
        return 0;
    }
    toks.resize(count);
    e->cached = toks;
    return (jint) count;
}

// Returns number of generated tokens, or negative error:
// -1 bad handle, -2 tokenize failed, -3 prompt too long for context, -4 decode failed
JNIEXPORT jint JNICALL
Java_com_clout_assistant_engine_LlamaBridge_nativeGenerate(JNIEnv *env, jobject, jlong h, jstring jprompt,
                                                           jint maxTokens, jfloat temp, jfloat topP,
                                                           jobject callback) {
    auto *e = (Engine *) h;
    if (!e) return -1;
    e->cancel = false;

    jclass cbCls = env->GetObjectClass(callback);
    jmethodID onToken = env->GetMethodID(cbCls, "onToken", "(Ljava/lang/String;)Z");

    const char *p = env->GetStringUTFChars(jprompt, nullptr);
    std::string prompt(p);
    env->ReleaseStringUTFChars(jprompt, p);

    int pr = prefill(e, prompt, maxTokens);
    if (pr == 1) return 0;
    if (pr < 0) return pr;

    llama_sampler *smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string pending;
    int produced = 0;
    for (; produced < maxTokens && !e->cancel; produced++) {
        llama_token t = llama_sampler_sample(smpl, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, t)) {
            llama_batch b = llama_batch_get_one(&t, 1);   // keep <|im_end|> in the cache for prefix reuse
            if (llama_decode(e->ctx, b) == 0) e->cached.push_back(t);
            break;
        }
        pending += tokenToPiece(e->vocab, t);
        size_t ok = validUtf8Prefix(pending);
        if (ok > 0) {
            std::string out = pending.substr(0, ok);
            pending.erase(0, ok);
            jstring js = env->NewStringUTF(out.c_str());
            jboolean cont = env->CallBooleanMethod(callback, onToken, js);
            env->DeleteLocalRef(js);
            if (!cont) e->cancel = true;
        }
        llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(e->ctx, b) != 0) { produced = -4; break; }
        e->cached.push_back(t);
    }
    llama_sampler_free(smpl);
    return produced;
}

}  // extern "C"
