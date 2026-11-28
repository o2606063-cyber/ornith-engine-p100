/* g4_moe_types.c -- host-only GGUF layout probe for the G4 MoE worker.
 *
 * No CUDA, no GPU, no window: links only against engine/src/gguf.c.
 *
 * For every layer it prints the four MoE weight families (gate_exps, up_exps,
 * down_exps, gate/up/down_shexp + the F32 router) with their real ggml type,
 * ne[], nbytes, actual row bytes (nbytes / rows) and the row bytes that
 * moe.cu's row_bytes_typed() would assume.  A mismatch there is exactly the
 * kind of bug that makes the expert-slab pointer arithmetic land outside the
 * buffer: on the device that is an illegal address raised ASYNCHRONOUSLY by
 * the GEMV kernel, i.e. it surfaces as a failed memcpy one stage later.
 *
 * ASCII only.
 */

#include <stdio.h>
#include <string.h>

#include "ornith.h"

#define MAXL 48

typedef struct { int id; const char *name; const char *suffix; } fam;

static long row_bytes_typed(int type, long ncols)
{
    switch (type) {
        case 0:  return ncols * 4;                      /* F32  */
        case 1:  return ncols * 2;                      /* F16  */
        case 12: return (ncols / 256) * 144;            /* Q4_K */
        case 14: return (ncols / 256) * 210;            /* Q6_K */
        default: return -1;
    }
}

static const char *tn(int t)
{
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 12: return "Q4_K";
        case 14: return "Q6_K";
        default: return "???";
    }
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1]
                                   : "/home/yu/models/ornith35b/ornith-q4.gguf";
    ornith_gguf *g = ornith_gguf_open(path);
    if (!g) return 4;

    static const fam fams[] = {
        { 0, "router ", "ffn_gate_inp.weight" },
        { 1, "shexpG ", "ffn_gate_inp_shexp.weight" },
        { 2, "gate   ", "ffn_gate_exps.weight" },
        { 3, "up     ", "ffn_up_exps.weight" },
        { 4, "down   ", "ffn_down_exps.weight" },
        { 5, "sh_gate", "ffn_gate_shexp.weight" },
        { 6, "sh_up  ", "ffn_up_shexp.weight" },
        { 7, "sh_down", "ffn_down_shexp.weight" },
    };
    const int nfam = (int)(sizeof(fams) / sizeof(fams[0]));

    long cap_gate = 0, cap_up = 0, cap_down = 0, cap_shexp = 0;
    long big = 0;
    int  bad = 0;

    /* per-type layer lists, so a single run states the distribution outright */
    int d_q4k[MAXL], d_q6k[MAXL], d_other[MAXL], sd_q4k[MAXL], sd_q6k[MAXL];
    int n_dq4 = 0, n_dq6 = 0, n_doth = 0, n_sdq4 = 0, n_sdq6 = 0;

    for (int il = 0; il < MAXL; il++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.%s", il, "ffn_gate_exps.weight");
        ornith_tensor *probe = ornith_gguf_find(g, nm);
        if (!probe) continue;

        printf("LAYER %2d\n", il);
        for (int f = 0; f < nfam; f++) {
            snprintf(nm, sizeof(nm), "blk.%d.%s", il, fams[f].suffix);
            ornith_tensor *t = ornith_gguf_find(g, nm);
            if (!t) {
                printf("  %s MISSING (%s)\n", fams[f].name, nm);
                bad++;
                continue;
            }
            const long cols  = (long)t->ne[0];
            const long rows  = (long)(t->ne[1] * t->ne[2] * t->ne[3]);
            const long rb    = (rows > 0) ? (long)(t->nbytes / rows) : 0;
            const long want  = row_bytes_typed(t->type, cols);
            const char *flag = "";
            if (want != rb) { flag = "  <== LAYOUT MISMATCH"; bad++; }
            printf("  %s type=%-4s ne=[%ld,%ld,%ld] cols=%4ld rows=%5ld"
                   " nbytes=%12ld row_bytes=%4ld assumed=%4ld%s\n",
                   fams[f].name, tn(t->type), (long)t->ne[0], (long)t->ne[1],
                   (long)t->ne[2], cols, rows, (long)t->nbytes, rb, want, flag);
            if (f == 2 && (long)t->nbytes > cap_gate) cap_gate = (long)t->nbytes;
            if (f == 3 && (long)t->nbytes > cap_up)   cap_up   = (long)t->nbytes;
            if (f == 4 && (long)t->nbytes > cap_down) cap_down = (long)t->nbytes;
            if (f >= 5 && (long)t->nbytes > cap_shexp) cap_shexp = (long)t->nbytes;
            if (f == 0 && (long)t->nbytes > big) big = (long)t->nbytes;
            if (f == 4) {
                if (t->type == 12)      d_q4k[n_dq4++] = il;
                else if (t->type == 14) d_q6k[n_dq6++] = il;
                else                    d_other[n_doth++] = il;
            }
            if (f == 7) {
                if (t->type == 12)      sd_q4k[n_sdq4++] = il;
                else if (t->type == 14) sd_q6k[n_sdq6++] = il;
            }
        }
    }

    printf("\nDIST ffn_down_exps   Q4_K (%d layers): ", n_dq4);
    for (int i = 0; i < n_dq4; i++) printf("%s%d", i ? "," : "", d_q4k[i]);
    printf("\nDIST ffn_down_exps   Q6_K (%d layers): ", n_dq6);
    for (int i = 0; i < n_dq6; i++) printf("%s%d", i ? "," : "", d_q6k[i]);
    if (n_doth) {
        printf("\nDIST ffn_down_exps   other  (%d layers): ", n_doth);
        for (int i = 0; i < n_doth; i++) printf("%s%d", i ? "," : "", d_other[i]);
    }
    printf("\nDIST ffn_down_shexp  Q4_K (%d layers): ", n_sdq4);
    for (int i = 0; i < n_sdq4; i++) printf("%s%d", i ? "," : "", sd_q4k[i]);
    printf("\nDIST ffn_down_shexp  Q6_K (%d layers): ", n_sdq6);
    for (int i = 0; i < n_sdq6; i++) printf("%s%d", i ? "," : "", sd_q6k[i]);
    printf("\n");

    printf("\nCAPS  gate_exps=%ld up_exps=%ld down_exps=%ld (single shexp=%ld,"
           " router=%ld)\n", cap_gate, cap_up, cap_down, cap_shexp, big);
    long capmax = cap_gate > cap_up ? cap_gate : cap_up;
    if (cap_down > capmax) capmax = cap_down;
    printf("CAP   selftest cap (= max of the 3 computed above) = %ld\n", capmax);
    printf("CHECK MoE_SH_BYTES in selftest.cu = 4194304 ; need >= %ld -> %s\n",
           cap_shexp > big ? cap_shexp : big,
           (long)4194304 >= (cap_shexp > big ? cap_shexp : big) ? "OK" : "TOO SMALL");
    printf("BAD   %d layout problem(s)\n", bad);

    ornith_gguf_close(g);
    return bad == 0 ? 0 : 1;
}
