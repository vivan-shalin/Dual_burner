#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <immintrin.h>

// Struct to pass configuration to CPU threads
typedef struct {
    int core_id;
} cpu_arg_t;

// Thread 1: Max out CPU cores with SIMD instructions
void* burn_cpu(void* arg) {
    cpu_arg_t* data = (cpu_arg_t*)arg;
    int core = data->core_id;

    // Pin thread to specific logical core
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

// Thread 2: Max out RAM by continuously writing to a massive memory block
void* burn_ram(void* arg) {
    long total_pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    size_t total_ram = total_pages * page_size;

    // Target ~92% of total RAM to avoid triggering the OS Out-Of-Memory (OOM) killer instantly
    size_t target_ram = (size_t)(total_ram * 0.92);

    printf("[+] Allocating ~%.2f GB of RAM...\n", (double)target_ram / (1024 * 1024 * 1024));

    char* ram_buffer = (char*)malloc(target_ram);
    if (!ram_buffer) {
        perror("Failed to allocate RAM");
        return NULL;
    }

    // Continuously write to all allocated RAM to force page faults and keep memory actively filled
    while (1) {
        // memset forces the OS to map physical pages and saturates memory bandwidth
        memset(ram_buffer, 0xFF, target_ram);
        memset(ram_buffer, 0x00, target_ram);
    }

    free(ram_buffer);
    return NULL;
}

int main() {
    long num_cores = sysconf(_SC_NPROCESSORS_ONLN);
    printf("[+] Maxing out %ld CPU cores and full physical RAM...\n", num_cores);

    pthread_t cpu_threads[num_cores];
    pthread_t ram_thread;
    cpu_arg_t cpu_args[num_cores];

    // Start RAM burner thread
    if (pthread_create(&ram_thread, NULL, burn_ram, NULL) != 0) {
        perror("Failed to launch RAM thread");
        return 1;
    }

    // Start CPU burner threads
    for (int i = 0; i < num_cores; i++) {
        cpu_args[i].core_id = i;
        if (pthread_create(&cpu_threads[i], NULL, burn_cpu, &cpu_args[i]) != 0) {
            perror("Failed to launch CPU thread");
            return 1;
        }
    }

    // Keep running
    pthread_join(ram_thread, NULL);
    for (int i = 0; i < num_cores; i++) {
        pthread_join(cpu_threads[i], NULL);
    }

    return 0;
}
