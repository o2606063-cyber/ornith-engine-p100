/* g102_solve_tri.cuh -- G102: triangular solve for the chunked delta-net.
 *
 * Solves  (I + A_s) X = RHS  for one CS x CS block per head, CS = 32, fp32.
 * A_s is strictly lower triangular, RHS is CS wide, so X is CS x CS.
 *
 * Nothing here is wired into an existing path yet.  The launcher refuses to
 * run unless ORNITH_DN_CHUNK is set to a non-zero value (default 0), so with
 * the default environment the returned code is non-zero and any caller keeps
 * whatever code it had.  deltanet.cu is NOT modified by G102 (see the md5 in
 * tmp/g102/G102-RESULT.md), so the pre-existing path is byte-identical.
 *
 * ASCII only.
 */

#ifndef ORNITH_CUDA_G102_SOLVE_TRI_CUH
#define ORNITH_CUDA_G102_SOLVE_TRI_CUH

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ORN_G102_CS 32

/* Return codes */
#define ORN_G102_OK        0   /* kernel launched                          */
#define ORN_G102_OFF       1   /* ORNITH_DN_CHUNK=0 (default): do not use  */
#define ORN_G102_BADARG    2   /* bad arguments / launch failure           */

/* Is the chunked path enabled at all?  Reads ORNITH_DN_CHUNK once, caches it.
 * 0 (default) -> disabled, existing paths must run untouched. */
int orn_dn_g102_on(void);

/* One block per head.  A_s/RHS/X are [n_head][CS][CS] fp32 contiguous.
 * t_rows = number of live rows in the chunk (1..32); rows >= t_rows must have
 * A_s row == 0 and are copied through from RHS.  Pass 32 (or 0) for the full
 * chunk, which is the only case that is bit-identical to llama.cpp. */
int orn_dn_solve_tri_cs32(const float * A_s,
                          const float * RHS,
                          float *       X,
                          int           n_head,
                          int           t_rows,
                          void *        stream);

#ifdef __cplusplus
}
#endif

#endif /* ORNITH_CUDA_G102_SOLVE_TRI_CUH */
