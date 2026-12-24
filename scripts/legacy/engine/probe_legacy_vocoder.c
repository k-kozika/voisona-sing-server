/* Collect four guarded RunNV fixtures; not used at synthesis runtime.
 * Usage: legacy-nv-probe DLL existing_output_directory
 */
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (WINAPI *init_fn)(unsigned, unsigned, unsigned, unsigned char *);
typedef int (WINAPI *run_fn)(void *, uint64_t, const float *, const float *, const float *, float *);
typedef void (WINAPI *finish_fn)(void *);

static unsigned char ror(unsigned char x, unsigned n) {
    return n ? (unsigned char)((x >> n) | (x << (8 - n))) : x;
}
static void *identity(const unsigned char encoded[50]) {
    const unsigned shifts[] = {0, 1, 7};
    char plain[51];
    for (unsigned i = 0; i < 50; i++) {
        unsigned source = i % 2 ? 49 - i / 2 : i / 2;
        plain[i] = (char)~ror(ror(encoded[source], shifts[i % 3]), 4);
    }
    plain[50] = 0;
    return (void *)(uintptr_t)strtoull(plain + 19, NULL, 10);
}
static float *buffer(size_t n) {
    float *p = malloc((n + 32) * sizeof(float));
    if (!p) exit(10);
    for (size_t i = 0; i < n + 32; i++) p[i] = 123456.0f;
    return p;
}
static int guards(const float *p, size_t n) {
    for (size_t i = 0; i < 16; i++)
        if (p[i] != 123456.0f || p[n + 16 + i] != 123456.0f) return 0;
    return 1;
}
static uint64_t hash(const float *p, size_t n) {
    uint64_t result = UINT64_C(14695981039346656037);
    const unsigned char *bytes = (const unsigned char *)p;
    for (size_t i = 0; i < n * sizeof(float); i++)
        result = (result ^ bytes[i]) * UINT64_C(1099511628211);
    return result;
}
static void dump(const char *directory, unsigned test, const char *role, const float *p, size_t n) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/case%u-%s.f32", directory, test, role);
    FILE *file = fopen(path, "wb");
    if (!file || fwrite(p, sizeof(float), n, file) != n || fclose(file)) exit(11);
}
static float random_value(uint32_t *state) {
    *state ^= *state << 13; *state ^= *state >> 17; *state ^= *state << 5;
    return ((float)(*state & 65535) / 32768.0f) - 1.0f;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) return 3;
    init_fn init = (init_fn)GetProcAddress(dll, "InitializeVocoder");
    run_fn run = (run_fn)GetProcAddress(dll, "RunNV");
    finish_fn finish = (finish_fn)GetProcAddress(dll, "FinalizeVocoder");
    if (!init || !run || !finish) return 4;
    float *samples = buffer(54240), *frames = buffer(9040), *output = buffer(48000);
    printf("{\"segment_length\":226,\"frame_period\":240,\"cases\":[");
    int failed = 0;
    for (unsigned test = 0; test < 4; test++) {
        uint32_t state = UINT32_C(0xdecafbad);
        for (size_t i = 0; i < 54240; i++) {
            float value = 0;
            if (test == 1) value = i % 240 == 0 ? 1.0f : 0.0f;
            if (test == 2) value = random_value(&state) * 0.1f;
            if (test == 3) value = (float)sin((double)i * 0.031) * 0.2f;
            samples[16 + i] = value;
        }
        for (size_t i = 0; i < 9040; i++) {
            float value = 0;
            if (test == 2) value = random_value(&state) * 0.5f;
            if (test == 3) value = i % 2 ? 2.0f : -2.0f;
            frames[16 + i] = value;
        }
        for (size_t i = 0; i < 48000; i++) output[16 + i] = NAN;
        dump(argv[2], test, "samples", samples + 16, 54240);
        dump(argv[2], test, "frames", frames + 16, 9040);
        uint64_t sample_hash = hash(samples + 16, 54240), frame_hash = hash(frames + 16, 9040);
        unsigned char encoded[50] = {0};
        int initialized = init(2, 226, 240, encoded);
        void *handle = initialized ? identity(encoded) : NULL;
        if (!handle) return 5;
        /* RunNV takes FRAME features first, SAMPLE features second. The DLL
         * copies arg3 to TFLite input1 and arg4 to input0 (Beta20 0x180024d60).
         * This differs from the order in TFLite's serialized input vector.
         */
        int ok = run(handle, 0, frames + 16, samples + 16, NULL, output + 16);
        finish(handle);
        int intact = guards(samples, 54240) && guards(frames, 9040) && guards(output, 48000);
        int unchanged = sample_hash == hash(samples + 16, 54240) && frame_hash == hash(frames + 16, 9040);
        size_t finite = 0;
        for (size_t i = 0; i < 48000; i++) finite += isfinite(output[16 + i]) != 0;
        dump(argv[2], test, "output", output + 16, 48000);
        printf("%s{\"case\":%u,\"ok\":%d,\"guards\":%d,\"input_unchanged\":%d,\"finite\":%zu,"
               "\"output_fnv1a\":\"%016llx\"}", test ? "," : "", test, ok, intact, unchanged, finite,
               (unsigned long long)hash(output + 16, 48000));
        fflush(stdout);
        if (!ok || !intact || !unchanged || finite != 48000) failed = 1;
    }
    printf("]}\n");
    FreeLibrary(dll);
    free(samples); free(frames); free(output);
    return failed;
}
