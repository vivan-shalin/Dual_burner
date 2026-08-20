#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <immintrin.h>

#define CHUNK_SIZE (256 * 1024 * 1024) // Allocate in 256 MB blocks

// Thread for CPU Saturation (SIMD AVX instructions)
void* burn_cpu(void* arg) {
    int core = *(int*)arg;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    __m256 vec_a = _mm256_set1_ps(1.000001f);
    __m256 vec_b = _mm256_set1_ps(1.000002f);

    while (1) {
        vec_a = _mm256_fmadd_ps(vec_a, vec_b, vec_b);
        vec_b = _mm256_fmadd_ps(vec_b, vec_a, vec_a);
        asm volatile("" : "+x"(vec_a), "+x"(vec_b));
    }
    return NULL;
}

// Thread for RAM Saturation
void* burn_ram(void* arg) {
    printf("[+] Allocating and locking physical RAM...\n");

    size_t total_allocated = 0;
    void** chunks = NULL;
    size_t num_chunks = 0;

    // Dynamically allocate memory in chunks until malloc fails or OS restricts
    while (1) {
        void* ptr = malloc(CHUNK_SIZE);
        if (!ptr) {
            printf("[!] Memory limit reached. Allocations stopped.\n");
            break; // Stop when no more RAM can be allocated
        }

        // CRITICAL STEP: Write to every 4KB page to force physical memory mapping
        char* char_ptr = (char*)ptr;
        for (size_t i = 0; i < CHUNK_SIZE; i += 4096) {
            char_ptr[i] = 1; // Touch the page
        }

        total_allocated += CHUNK_SIZE;
        num_chunks++;
        chunks = realloc(chunks, sizeof(void*) * num_chunks);
        chunks[num_chunks - 1] = ptr;

        printf("[+] Physical RAM mapped: %.2f GB\n", (double)total_allocated / (1024 * 1024 * 1024));
        usleep(50000); // 50ms pause to let System Monitors register the increase
    }

    // Continuously cycle through memory to keep pages active and prevent swapping
    printf("[+] RAM filled. Continuously refreshing pages to hold 100%% load...\n");
    while (1) {
        for (size_t c = 0; c < num_chunks; c++) {
            char* char_ptr = (char*)chunks[c];
            for (size_t i = 0; i < CHUNK_SIZE; i += 4096) {
                char_ptr[i]++; // Keep pages dirty and locked in RAM
            }
        }
    }

    return NULL;
}

int main() {
    long num_cores = sysconf(_SC_NPROCESSORS_ONLN);
    printf("[+] Target: Max out %ld CPU Cores + 100%% System RAM\n", num_cores);

    pthread_t cpu_threads[num_cores];
    pthread_t ram_thread;
    int core_ids[num_cores];

    // Start RAM filling thread
    pthread_create(&ram_thread, NULL, burn_ram, NULL);

    // Start CPU cores threads
    for (int i = 0; i < num_cores; i++) {
        core_ids[i] = i;
        pthread_create(&cpu_threads[i], NULL, burn_cpu, &core_ids[i]);
    }

    pthread_join(ram_thread, NULL);
    for (int i = 0; i < num_cores; i++) {
        pthread_join(cpu_threads[i], NULL);
    }

    return 0;
}
