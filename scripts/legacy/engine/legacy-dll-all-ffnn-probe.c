/* FFNN-only research probe, not a synthesis backend.
 * Supply exact float counts from the paired .tsnvoice configuration.
 */
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (WINAPI *init_fn)(unsigned, unsigned char *);
typedef int (WINAPI *run_fn)(void *, const float *, float *);
typedef void (WINAPI *finish_fn)(void *);
typedef int (WINAPI *nv_init_fn)(unsigned, unsigned, unsigned, unsigned char *);
typedef int (WINAPI *nv_run_fn)(void *, uint64_t, const float *, const float *, const float *, float *);

static unsigned char ror(unsigned char x, unsigned n) {
    return n ? (unsigned char)((x >> n) | (x << (8 - n))) : x;
}

static void *identity(const unsigned char *encoded, char plain[51]) {
    const unsigned shifts[] = {0, 1, 7};
    for (unsigned i = 0; i < 50; i++) {
        unsigned source = i % 2 ? 49 - i / 2 : i / 2;
        plain[i] = (char)~ror(ror(encoded[source], shifts[i % 3]), 4);
    }
    plain[50] = 0;
    return (void *)(uintptr_t)strtoull(plain + 19, NULL, 10);
}

static float *buffer(size_t n) {
    if (!n || n > 20000000) return NULL;
    float *p = malloc((n + 32) * sizeof(float));
    if (p) for (size_t i = 0; i < n + 32; i++) p[i] = 123456.0f;
    return p;
}

static int guards(const float *p, size_t n) {
    for (size_t i = 0; i < 16; i++)
        if (p[i] != 123456.0f || p[n + 16 + i] != 123456.0f) return 0;
    return 1;
}

static void stats(const float *p, size_t n) {
    double square = 0, peak = 0;
    size_t finite = 0;
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; i++) {
        if (isfinite(p[i])) {
            finite++;
            square += (double)p[i] * p[i];
            if (fabs(p[i]) > peak) peak = fabs(p[i]);
        }
        unsigned char bytes[4];
        memcpy(bytes, p + i, 4);
        for (size_t j = 0; j < 4; j++) hash = (hash ^ bytes[j]) * UINT64_C(1099511628211);
    }
    printf("\"finite\":%zu,\"count\":%zu,\"rms\":%.12g,\"peak\":%.12g,\"fnv1a\":\"%016llx\"",
           finite, n, sqrt(square / n), peak, (unsigned long long)hash);
}

int main(int argc, char **argv) {
    if (argc != 8 && argc != 9) {
        fprintf(stderr, "usage: probe DLL FFNN_in FFNN_out CNN1_in CNN1_out CNN2_in CNN2_out [--nv]\n");
        return 2;
    }
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) { fprintf(stderr, "LoadLibrary failed: %lu\n", (unsigned long)GetLastError()); return 3; }
    init_fn init = (init_fn)GetProcAddress(dll, "Initialize");
    finish_fn finish = (finish_fn)GetProcAddress(dll, "Finalize");
    if (!init || !finish) return 4;
    unsigned char encoded[50] = {0};
    char plain[51];
    int initialized = init(2, encoded);
    void *handle = initialized ? identity(encoded, plain) : NULL;
    if (!handle) { fprintf(stderr, "Initialize/identity failed\n"); return 5; }
    printf("{\"library\":\"%.19s\",\"initialize\":%d,\"modules\":[", plain, initialized);
    fflush(stdout);
    const char *roles[] = {"RunFFNN", "RunCNN1", "RunCNN2"};
    int failed = 0;
    for (size_t role = 0; role < 1; role++) {
        size_t ni = strtoull(argv[2 + role * 2], NULL, 10);
        size_t no = strtoull(argv[3 + role * 2], NULL, 10);
        float *input = buffer(ni), *output = buffer(no);
        run_fn run = (run_fn)GetProcAddress(dll, roles[role]);
        if (!input || !output || !run) return 6;
        printf("%s{\"role\":\"%s\",\"inputs\":%zu,\"outputs\":%zu,\"cases\":[",
               role ? "," : "", roles[role], ni, no);
        for (size_t test = 0; test < 4; test++) {
            float value = test == 1 ? 0.25f : 0.0f;
            uint32_t state = 0x12345678;
            for (size_t i = 0; i < ni; i++) {
                state ^= state << 13; state ^= state >> 17; state ^= state << 5;
                input[16+i] = test < 2 ? value : (test == 2 ? ((float)(state & 65535) / 16384.0f - 2.0f) : (i % 2 ? 100.0f : -100.0f));
            }
            for (size_t i = 0; i < no; i++) output[16 + i] = NAN;
            uint64_t start = GetTickCount64();
            int ok = run(handle, input + 16, output + 16);
            int intact = guards(input, ni) && guards(output, no);
            printf("%s{\"case\":%zu,\"ok\":%d,\"guards\":%d,\"elapsed_ms\":%llu,",
                   test ? "," : "", test, ok, intact, (unsigned long long)(GetTickCount64() - start));
            stats(output + 16, no);
            printf("}"); fflush(stdout);
            const char *dump = getenv("VOISONA_PROBE_DUMP_DIR");
            if (dump) {
                char path[4096];
                snprintf(path, sizeof(path), "%s/%s-%zu.f32", dump, roles[role], test);
                if (test == 2 || test == 3) {
                    char inpath[4096]; snprintf(inpath, sizeof(inpath), "%s/input-%zu.f32", dump, test);
                    FILE *infile = fopen(inpath, "wb"); if (!infile) return 11;
                    fwrite(input + 16, sizeof(float), ni, infile); fclose(infile);
                }
                FILE *file = fopen(path, "wb");
                if (!file || fwrite(output + 16, sizeof(float), no, file) != no) return 10;
                fclose(file);
            }
            if (!ok || !intact) failed = 1;
        }
        printf("]}");
        free(input); free(output);
    }
    run_fn dur = (run_fn)GetProcAddress(dll, "RunDURNN");
    /* Opt in only after statically verifying an always-false duration stub. */
    printf("],\"duration_null_probe\":");
    if (dur && getenv("VOISONA_PROBE_DURATION_STUB"))
        printf("%d", dur(handle, NULL, NULL));
    else
        printf("null");
    finish(handle);
    if (argc == 9 && !strcmp(argv[8], "--nv")) {
        nv_init_fn init_nv = (nv_init_fn)GetProcAddress(dll, "InitializeVocoder");
        nv_run_fn run_nv = (nv_run_fn)GetProcAddress(dll, "RunNV");
        finish_fn end_nv = (finish_fn)GetProcAddress(dll, "FinalizeVocoder");
        if (!init_nv || !run_nv || !end_nv) return 7;
        initialized = init_nv(2, 226, 240, encoded);
        handle = initialized ? identity(encoded, plain) : NULL;
        if (!handle) return 8;
        float *samples = buffer(54240), *latent = buffer(9040), *output = buffer(48000);
        if (!samples || !latent || !output) return 9;
        for (size_t i = 0; i < 54240; i++) samples[16 + i] = i % 240 == 0 ? 1.0f : 0.0f;
        memset(latent + 16, 0, 9040 * sizeof(float));
        for (size_t i = 0; i < 48000; i++) output[16 + i] = NAN;
        int ok = run_nv(handle, 0, samples + 16, latent + 16, NULL, output + 16);
        int intact = guards(samples, 54240) && guards(latent, 9040) && guards(output, 48000);
        printf(",\"vocoder\":{\"ok\":%d,\"guards\":%d,", ok, intact);
        stats(output + 16, 48000); printf("}");
        if (!ok || !intact) failed = 1;
        end_nv(handle);
        free(samples); free(latent); free(output);
    }
    printf("}\n");
    FreeLibrary(dll);
    return failed;
}
