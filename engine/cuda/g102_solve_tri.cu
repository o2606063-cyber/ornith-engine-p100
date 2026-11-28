/* g102_solve_tri.cu -- G102: chunked delta-net triangular solve, CS = 32, fp32.
 *
 * WHAT THIS SOLVES
 * ----------------
 *   (I + A_s) X = RHS          A_s strictly lower (A_s[i][j] = 0 for j >= i)
 *   X[i][:] = RHS[i][:] - sum_{j<i} A_s[i][j] * X[j][:]
 *
 * Forward substitution (forward substitution), never an explicit inverse: 16x fewer FLOPs
 * than a 32x32 inverse and, more importantly, the same rounding structure as
 * the reference so an ill-conditioned I + A_s degrades gracefully instead of
 * amplifying an inverse's error.
 *
 * WHY THIS EXACT SHAPE -- llama.cpp's order, reproduced bit for bit
 * ----------------------------------------------------------------
 * The reference is _refsrc/llamacuda/solve_tri.cu:89-176, kernel
 * `solve_tri_f32_fast<n,k>` as instantiated for n = 32, k = 32
 * (solve_tri.cu:198-203 -> solve_tri_f32_cuda dispatch, called from
 * delta-net-base.cpp:166 ggml_solve_tri(lhs, -attn, true, true, false)).
 *
 * Facts read out of that source, not guessed:
 *
 * 1. DIRECTION: rows are the sequential axis.  The loop `for (row = 0; row < n;
 *    ++row)` walks the unknown vector forward, i.e. row-by-row (row-oriented)
 *    forward substitution, not column-by-column.  Columns are *parallel*, not
 *    sequential: threadIdx.y selects the RHS column (solve_tri.cu:107
 *    `col_idx = threadIdx.y`, grid.y = k), threadIdx.x is the lane.
 *
 * 2. PER-ROW INNER SUM IS A WARP BUTTERFLY, NOT A RUNNING SUM: for a fixed
 *    row the reduction over j is computed by all 32 lanes at once and folded
 *    with warp_reduce_sum (common.cuh:456-462), which is
 *        for (offset = 16; offset > 0; offset >>= 1)
 *            x += __shfl_xor_sync(0xffffffff, x, offset, 32);
 *    i.e. the five butterfly stages  xor 16, xor 8, xor 4, xor 2, xor 1.
 *    That is a fixed pairwise TREE over j, not a left-to-right accumulation:
 *    after the first stage the partial sums are (a_j + a_{j^16}), after the
 *    second ((a_j + a_{j^16}) + (a_{j^8} + a_{j^24})), and so on.  Adding the
 *    terms in index order instead (a_0 + a_1 + ... in one thread) gives a
 *    different result in the last bits -- this is the single most important
 *    thing on this ticket, and it is why we do not use the "one thread owns
 *    one column, loop j" formulation.
 *
 * 3. The guarded term: sum = 0.0f; if (lane < row) sum += A[row][lane] * x[lane]
 *    (solve_tri.cu:143-147), so lanes with lane >= row contribute an exact 0.0f
 *    and the butterfly still runs over all 32 lanes.  Zero contributions are
 *    exact in fp32 (0 + v == v), so the guarded form and an unguarded form
 *    with A_s zeroed above the diagonal produce identical bits -- we keep the
 *    guard anyway, it also skips the FFMA.
 *
 * 4. Diagonal: llama.cpp computes x = (x - sum) / A[row][row] (solve_tri.cu:150)
 *    where its A is lhs = I + A_s, so its diagonal is exactly 1.0f.  Dividing
 *    by 1.0f is an exact IEEE identity (and cuBLAS cannot be reached with a
 *    non-unit diagonal either: ggml_solve_tri is called with `uni = false` but
 *    the matrix handed over is I + A_s).  Our interface hands us the
 *    STRICTLY lower A_s (diagonal unused, see the ticket's fixed convention),
 *    so the division is dropped rather than read as /0.  x = (x - sum) / 1.0f
 *    and x = x - sum are the same float for every input, hence bit-identical.
 *
 * 5. Layout of x within the warp: lane L holds x[L] for its column, n = 32 <=
 *    WARP_SIZE so only the `x_low` half of solve_tri.cu:135-152 is used and the
 *    second loop (:154-166) does not execute.  One warp = one RHS column.
 *
 * Bit-exactness vs. llama.cpp therefore rests on: same row order, same five
 * butterfly stages in the same order, same (x - sum) / diag expression.  The
 * expression below is written with the same operators in the same order.
 *
 * THREAD MAPPING / OCCUPANCY
 * --------------------------
 * blockDim = (32, 32) = 1024 threads = 32 warps: warp c handles RHS column c,
 * lane L handles row L of that column.  Every warp is busy on every row, so a
 * block has 32 warps of real work -- the naive "blockDim = 32, one thread per
 * column, serial j" mapping would leave 31/32 of an SM idle.  Grid = one block
 * per (head, chunk): the solve of chunk c depends on nothing but chunk c, so
 * the grid is n_chunks * n_heads blocks and needs no cross-block sync.
 *
 * Cost at CS = 32, per head per chunk:
 *   useful MAC        sum_{i<32} i * 32 = 32*496       = 15,872  (= CS^2(CS-1)/2)
 *   predicated FFMA   lanes incl. the j == i lane       = 16,896
 *   butterfly adds    5 stages * 32 rows * 32 columns    =  5,120  (the price of
 *                                                      the tree order)
 *   divides           32 * 32                            =  1,024
 * G98's 16,384 is CS^3/2, which counts the diagonal term; the exact strictly
 * lower count is 15,872 (3.2% less).
 *
 * All fp32. No half, no half2, no bf16, no fast-math, no ftz, no P2P.
 * ASCII only.
 */

#include <cstdlib>
#include <cstdio>

#include <cuda_runtime.h>

#include "g102_solve_tri.cuh"

#define G102_CS      32
#define G102_FULL    0xffffffffu

/* ============================================================== the kernel */

/* One block = one head's 32x32 solve.  A_s, RHS, X are [CS][CS] row major,
 * i.e. element [i][j] at i * CS + j, matching ggml's contiguous f32 block. */
__global__ __launch_bounds__(G102_CS * G102_CS, 1)
void g102_solve_tri_kernel(const float * __restrict__ A_s,
                           const float * __restrict__ RHS,
                           float * __restrict__ X,
                           const int t_rows)
{
    const int lane = threadIdx.x;              /* row index inside the warp  */
    const int col  = threadIdx.y;              /* RHS column                 */
    const int h    = blockIdx.x;               /* head (and chunk) index     */
    const int rows = (t_rows > 0 && t_rows < G102_CS) ? t_rows : G102_CS;

    __shared__ float sA[G102_CS * G102_CS];    /* 32*32*4 = 4 KB            */

    const float * const Ah = A_s + (size_t) h * (G102_CS * G102_CS);
    const float * const Bh = RHS + (size_t) h * (G102_CS * G102_CS);
    float * const       Xh = X   + (size_t) h * (G102_CS * G102_CS);

    /* cooperative load: blockDim is exactly CS x CS = 1024, so one thread owns
     * exactly one element -- the flat pattern of solve_tri.cu:125-131 without
     * the loop bound the compiler cannot fold. */
    sA[col * G102_CS + lane] = Ah[col * G102_CS + lane];
    __syncthreads();

    /* x holds this column's unknown for the row this lane owns */
    float x = Bh[lane * G102_CS + col];

    #pragma unroll 1
    for (int row = 0; row < rows; ++row) {
        float sum = 0.0f;
        if (lane < row) {
            sum += sA[row * G102_CS + lane] * x;
        }
        /* llama.cpp warp_reduce_sum: butterfly, xor 16,8,4,2,1 -- do not
         * reorder, the grouping of j decides the last bits. */
        sum += __shfl_xor_sync(G102_FULL, sum, 16);
        sum += __shfl_xor_sync(G102_FULL, sum,  8);
        sum += __shfl_xor_sync(G102_FULL, sum,  4);
        sum += __shfl_xor_sync(G102_FULL, sum,  2);
        sum += __shfl_xor_sync(G102_FULL, sum,  1);

        if (lane == row) {
            /* == (x - sum) / 1.0f , i.e. solve_tri.cu:150 with lhs = I + A_s */
            x = x - sum;
        }
    }

    Xh[lane * G102_CS + col] = x;
}

/* ============================================================== host side */

int orn_dn_g102_on(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char * e = getenv("ORNITH_DN_CHUNK");
        cached = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return cached;
}

int orn_dn_solve_tri_cs32(const float * A_s,
                          const float * RHS,
                          float *       X,
                          int           n_head,
                          int           t_rows,
                          void *        stream)
{
    /* DEFAULT OFF: with ORNITH_DN_CHUNK unset/0 we never touch the device, so
     * every existing code path stays exactly as it was. */
    if (!orn_dn_g102_on()) {
        return ORN_G102_OFF;
    }
    if (A_s == NULL || RHS == NULL || X == NULL || n_head <= 0) {
        return ORN_G102_BADARG;
    }

    const dim3 threads(G102_CS, G102_CS);   /* 1024: warp c = column c */
    const dim3 grid(n_head);

    g102_solve_tri_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
            A_s, RHS, X, t_rows);

    return (cudaGetLastError() == cudaSuccess) ? ORN_G102_OK : ORN_G102_BADARG;
}
