/*==============================================================================*/
/* Programme : rehaussement_cuda.cu                                             */
/* Objet     : Rehaussement de contraste sur GPU (CUDA)                         */
/*                                                                              */
/* Même traitement que TP1/src/rehaussement.c :                                 */
/*     facteur = 255 / (max - min)                                              */
/*     out[i]  = (int)((in[i] - min) * facteur)                                 */
/*                                                                              */
/* Deux kernels :                                                               */
/*   1. kernel_min_max   : réduction en mémoire partagée dans chaque bloc,      */
/*                         puis 1 atomicMin / atomicMax par bloc                */
/*   2. kernel_etalement : 1 thread = 1 pixel                                   */
/*                                                                              */
/* Usage : ./rehaussement_cuda image.pgm [threads_par_bloc]                     */
/*         threads_par_bloc : puissance de 2, entre 32 et 1024 (défaut 256)     */
/*==============================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "GPUExecMeasurements.h"

/*==============================================================================*/
/* Constantes et macros utiles                                                  */
/*==============================================================================*/
#define MAX_CHAINE 256
#define MAX_VALEUR 255
#define NBPOINTSPARLIGNES 15
#define THREADS_PAR_BLOC 256

#define MIN(a,b) ((a) < (b) ? (a) : (b))
#define MAX(a,b) ((a) > (b) ? (a) : (b))

#define CHECK_ALLOC(ptr) if (!(ptr)) { fprintf(stderr, "Erreur d'allocation mémoire\n"); exit(EXIT_FAILURE); }

/* Toute fonction CUDA renvoie un code d'erreur : on l'affiche et on s'arrête */
#define CHECK_CUDA(appel) {                                                    \
    cudaError_t err = (appel);                                                 \
    if (err != cudaSuccess) {                                                  \
        fprintf(stderr, "Erreur CUDA (%s:%d) : %s\n", __FILE__, __LINE__,      \
                cudaGetErrorString(err));                                      \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}

/*==============================================================================*/
/* Structures                                                                   */
/*==============================================================================*/
typedef struct {
    int width;
    int height;
    int maxval;
    int **data;
} ImagePGM;

/*==============================================================================*/
/* Allocation et libération d'image                                             */
/*==============================================================================*/
int **alloc_image(int height, int width) {
    int **img = (int **)malloc(height * sizeof(int *));
    CHECK_ALLOC(img);
    for (int i = 0; i < height; i++) {
        img[i] = (int *)calloc(width, sizeof(int));
        CHECK_ALLOC(img[i]);
    }
    return img;
}

void free_image(ImagePGM img) {
    for (int i = 0; i < img.height; i++)
        free(img.data[i]);
    free(img.data);
}

/*==============================================================================*/
/* Lecture d'un fichier PGM ASCII (format P2)                                   */
/*==============================================================================*/
ImagePGM read_pgm(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        perror("Erreur ouverture fichier source");
        exit(EXIT_FAILURE);
    }

    ImagePGM img;
    char line[MAX_CHAINE];

    if (!fgets(line, sizeof(line), f) || strncmp(line, "P2", 2) != 0) {
        fprintf(stderr, "Erreur : format non supporté (P2 attendu)\n");
        exit(EXIT_FAILURE);
    }

    do {
        if (!fgets(line, sizeof(line), f)) {
            fprintf(stderr, "Erreur lecture dimensions\n");
            exit(EXIT_FAILURE);
        }
    } while (line[0] == '#');

    sscanf(line, "%d %d", &img.width, &img.height);
    if (fscanf(f, "%d", &img.maxval) != 1) {
        fprintf(stderr, "Erreur lecture maxval\n");
        exit(EXIT_FAILURE);
    }

    img.data = alloc_image(img.height, img.width);

    for (int i = 0; i < img.height; i++)
        for (int j = 0; j < img.width; j++)
            if (fscanf(f, "%d", &img.data[i][j]) != 1) {
                fprintf(stderr, "Erreur lecture pixel (%d, %d)\n", i, j);
                exit(EXIT_FAILURE);
            }

    fclose(f);
    return img;
}

/*==============================================================================*/
/* Écriture d'un fichier PGM ASCII (format P2)                                  */
/*==============================================================================*/
void write_pgm(const char *filename, ImagePGM img) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        perror("Erreur ouverture fichier destination");
        exit(EXIT_FAILURE);
    }

    fprintf(f, "P2\n");
    fprintf(f, "# Image étalée automatiquement\n");
    fprintf(f, "%d %d\n%d\n", img.width, img.height, img.maxval);

    int n = 0;
    for (int i = 0; i < img.height; i++) {
        for (int j = 0; j < img.width; j++) {
            fprintf(f, "%3d ", img.data[i][j]);
            n++;
            if (n == NBPOINTSPARLIGNES) {
                n = 0;
                fprintf(f, "\n");
            }
        }
    }
    fprintf(f, "\n");
    fclose(f);
}

/*==============================================================================*/
/* Kernel 1 : recherche du min et du max                                        */
/*                                                                              */
/* Chaque thread charge un pixel dans la mémoire partagée du bloc. On réduit    */
/* ensuite en arbre : à chaque étape, la moitié des threads compare sa case     */
/* avec celle située "pas" cases plus loin. Après log2(blockDim.x) étapes, la   */
/* case 0 contient le min (ou le max) du bloc. Le thread 0 combine ce résultat  */
/* avec le résultat global par une opération atomique.                          */
/* blockDim.x doit être une puissance de 2.                                     */
/*==============================================================================*/
__global__ void kernel_min_max(const unsigned char *in, int n, int *min_max) {
    extern __shared__ int partage[];
    int *s_min = partage;
    int *s_max = partage + blockDim.x;

    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;

    /* Les threads en dehors de l'image prennent des valeurs neutres */
    s_min[t] = (i < n) ? in[i] : MAX_VALEUR;
    s_max[t] = (i < n) ? in[i] : 0;
    __syncthreads();

    for (int pas = blockDim.x / 2; pas > 0; pas /= 2) {
        if (t < pas) {
            s_min[t] = min(s_min[t], s_min[t + pas]);
            s_max[t] = max(s_max[t], s_max[t + pas]);
        }
        __syncthreads();
    }

    if (t == 0) {
        atomicMin(&min_max[0], s_min[0]);
        atomicMax(&min_max[1], s_max[0]);
    }
}

/*==============================================================================*/
/* Kernel 2 : étalement du contraste, 1 thread = 1 pixel                        */
/*                                                                              */
/* Le min et le max sont lus directement dans la mémoire du GPU : ils n'ont     */
/* pas besoin de repasser par le CPU entre les deux kernels.                    */
/*==============================================================================*/
__global__ void kernel_etalement(const unsigned char *in, unsigned char *out, int n,
                                 const int *min_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int min = min_max[0];
    int max = min_max[1];

    if (max == min) {
        out[i] = in[i];
        return;
    }

    /* Même calcul que la version séquentielle → même résultat au pixel près */
    float facteur = (float)(MAX_VALEUR) / (float)(max - min);
    out[i] = (unsigned char)(int)((in[i] - min) * facteur);
}

/*==============================================================================*/
/* Programme principal                                                          */
/*==============================================================================*/
int main(int argc, char **argv) {

    if (argc != 2 && argc != 3) {
        fprintf(stderr, "Usage : %s image.pgm [threads_par_bloc]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int threads = (argc == 3) ? atoi(argv[2]) : THREADS_PAR_BLOC;
    if (threads < 32 || threads > 1024 || (threads & (threads - 1)) != 0) {
        fprintf(stderr, "threads_par_bloc doit être une puissance de 2 entre 32 et 1024\n");
        return EXIT_FAILURE;
    }

    char srcFile[MAX_CHAINE];
    char dstFile[MAX_CHAINE + 16];

    snprintf(srcFile, sizeof(srcFile), "%s", argv[1]);
    snprintf(dstFile, sizeof(dstFile), "%s_cuda.pgm", argv[1]);

    printf("Lecture du fichier : %s\n", srcFile);
    ImagePGM input = read_pgm(srcFile);

    ImagePGM output;
    output.width = input.width;
    output.height = input.height;
    output.maxval = input.maxval;
    output.data = alloc_image(input.height, input.width);

    /* Comme pour AVX, l'image est copiée dans un tableau 1D contigu d'octets :
       c'est ce tableau qui sera envoyé au GPU en une seule copie. */
    int w = input.width;
    int n = input.width * input.height;
    size_t taille = n * sizeof(unsigned char);

    unsigned char *h_in = (unsigned char *)malloc(taille);
    unsigned char *h_out = (unsigned char *)malloc(taille);
    CHECK_ALLOC(h_in);
    CHECK_ALLOC(h_out);

    for (int i = 0; i < input.height; i++)
        for (int j = 0; j < w; j++)
            h_in[i * w + j] = (unsigned char)input.data[i][j];

    int blocs = (n + threads - 1) / threads;
    int min_max_init[2] = { MAX_VALEUR, 0 };

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU : %s\n", prop.name);
    printf("Traitement de l'image (%dx%d) : %d blocs de %d threads...\n",
           input.width, input.height, blocs, threads);

    /* Allocation sur le GPU (hors mesure, comme l'allocation de l'image côté CPU) */
    unsigned char *d_in, *d_out;
    int *d_min_max;
    CHECK_CUDA(cudaMalloc((void **)&d_in, taille));
    CHECK_CUDA(cudaMalloc((void **)&d_out, taille));
    CHECK_CUDA(cudaMalloc((void **)&d_min_max, 2 * sizeof(int)));

    /* Le premier appel CUDA crée le contexte, ce qui prend plusieurs dizaines de ms,
       et le premier lancement de chaque kernel charge son code sur le GPU
       (chargement paresseux, par défaut depuis CUDA 12). On fait donc un tour
       "à vide" non mesuré pour que ces coûts uniques ne faussent pas la mesure. */
    CHECK_CUDA(cudaMemset(d_in, 0, taille));
    CHECK_CUDA(cudaMemcpy(d_min_max, min_max_init, 2 * sizeof(int), cudaMemcpyHostToDevice));
    kernel_min_max<<<blocs, threads, 2 * threads * sizeof(int)>>>(d_in, n, d_min_max);
    kernel_etalement<<<blocs, threads>>>(d_in, d_out, n, d_min_max);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    float tps_h2d, tps_min_max, tps_etalement, tps_d2h;
    InitGPUTimer;

    /* 1. Copie de l'image et initialisation du min/max : CPU → GPU */
    StartGPUTimer;
    CHECK_CUDA(cudaMemcpy(d_in, h_in, taille, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_min_max, min_max_init, 2 * sizeof(int), cudaMemcpyHostToDevice));
    StopGPUTimer;
    tps_h2d = GPUExecTps;

    /* 2. Recherche du min et du max */
    StartGPUTimer;
    kernel_min_max<<<blocs, threads, 2 * threads * sizeof(int)>>>(d_in, n, d_min_max);
    StopGPUTimer;
    CHECK_CUDA(cudaGetLastError());
    tps_min_max = GPUExecTps;

    /* 3. Étalement du contraste */
    StartGPUTimer;
    kernel_etalement<<<blocs, threads>>>(d_in, d_out, n, d_min_max);
    StopGPUTimer;
    CHECK_CUDA(cudaGetLastError());
    tps_etalement = GPUExecTps;

    /* 4. Copie du résultat : GPU → CPU */
    StartGPUTimer;
    CHECK_CUDA(cudaMemcpy(h_out, d_out, taille, cudaMemcpyDeviceToHost));
    StopGPUTimer;
    tps_d2h = GPUExecTps;

    float tps_kernels = tps_min_max + tps_etalement;
    float tps_total = tps_h2d + tps_kernels + tps_d2h;

    PrintGPUExecutionTime("Transfert CPU -> GPU", tps_h2d);
    PrintGPUExecutionTime("Kernel min/max      ", tps_min_max);
    PrintGPUExecutionTime("Kernel etalement    ", tps_etalement);
    PrintGPUExecutionTime("Transfert GPU -> CPU", tps_d2h);
    PrintGPUExecutionTime("Kernels seuls       ", tps_kernels);

    /* Ligne lue par tools/benchmark.py : temps total, transferts compris,
       pour une comparaison honnête avec les versions CPU. */
    printf("Temps de calcul %2.6f ms\n", tps_total);

    int min_max[2];
    CHECK_CUDA(cudaMemcpy(min_max, d_min_max, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    printf("Min = %d, Max = %d\n", min_max[0], min_max[1]);

    for (int i = 0; i < output.height; i++)
        for (int j = 0; j < w; j++)
            output.data[i][j] = (int)h_out[i * w + j];

    printf("Écriture du fichier résultat : %s\n", dstFile);
    write_pgm(dstFile, output);

    cudaEventDestroy(startGPU);
    cudaEventDestroy(stopGPU);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_min_max);
    free(h_in);
    free(h_out);
    free_image(input);
    free_image(output);

    printf("Traitement terminé avec succès.\n");
    return EXIT_SUCCESS;
}
