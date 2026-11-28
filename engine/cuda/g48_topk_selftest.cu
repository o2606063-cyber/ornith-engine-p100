/* G48: stand-alone driver for moe.cu's 12-case top-k self-test.
 *
 * WHY: `ORNITH_G47_SELFTEST=1` only fires from `route_topk_launch()`, which the
 * FUSED path deliberately bypasses -- and a model run costs 4 minutes of router
 * weight upload for 12 vectors of 256 floats.  This calls the same exported
 * function on the same object file, so the evidence comes from the shipped
 * moe.o, without loading a model.  Run it with the window open:
 *     CUDA_VISIBLE_DEVICES=1 ./bin/g48-topk-selftest
 * (device must be the sm_60 P100: the objects carry sm_60 cubins only.) */
#include <cstdio>
#include <cstdlib>

extern "C" int orn_topk_selftest(void);

int main(void)
{
    const int rc = orn_topk_selftest();
    printf("G48_TOPK_SELFTEST|rc=%d|status=%s\n", rc, rc == 0 ? "PASS" : "FAIL");
    fflush(stdout);
    return rc == 0 ? 0 : 1;
}
