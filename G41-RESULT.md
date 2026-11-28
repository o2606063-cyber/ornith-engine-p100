# G41 -- the G0 dump is now protected (2026-11-28)

Owner: Worker G41.  CPU only.  Nothing in this ticket was allowed to touch a GPU.
Host: debian / 192.168.50.127, project /home/yu/orith-bench.

---

## 1. The dump was rebuilt from the CPU fp32 oracle

Third identical accident: /home/yu/ornith-dumps/g0 had 204 files but every
activation was 8192 B (one row) instead of 40960 B (five rows), total
2,667,292 B instead of 9,286,428 B.  g2 read 1/11 instead of 9/11.

Rebuild (sanctioned path, not a hand-typed command):

    bash engine/tools/rebuild-g0.sh --force

Result, verified twice (once on the staging copy, once on the installed dump):

    files        204   = 203 *.f32 + manifest.jsonl
    rows/tag     5     for all 202 activation tags; logits is 1 x 248320 by design
    file bytes   202 x 40960 + 993280 + 19228
    total bytes  9,286,428   (exact, not just within 1%)
    manifest     203 lines, every activation  "shape":[5,2048]
    identity     max_identity_err=0.000e+00 at all five positions
    md5          204/204 identical to the recorded oracle fingerprint
    cross-check  byte-identical to /tmp/dump-c1all, an independent oracle run

Oracle wall time: 2-7 s per rebuild (5 prompt tokens, prefill 1.6 s).

## 2. Three layers of protection

### Layer 1 -- read-only

    dr-xr-xr-x  /home/yu/ornith-dumps/g0        (0555, no w bit anywhere)
    -r--r--r--  every *.f32 and manifest.jsonl  (0444)

Proof that it actually holds (this is the whole point):

    $ touch /home/yu/ornith-dumps/g0/G41_CANARY
    touch: cannot touch '...': Permission denied            exit=1
    $ rm /home/yu/ornith-dumps/g0/embd.f32
    rm: cannot remove '...': Permission denied              exit=1
    $ mkdir /home/yu/ornith-dumps/g0/subdir
    mkdir: cannot create directory '...': Permission denied exit=1

and the accident itself, replayed on purpose:

    $ ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0 ./bin/ornith-run <gguf> \
        --ids 760,6511,314,9338,369 --n-predict 0
    ornith: dump -> /home/yu/ornith-dumps/g0 (rows per tag: 1, newest token only)
    ornith: dump: cannot open /home/yu/ornith-dumps/g0/embd.f32
    ornith: dump: cannot open /home/yu/ornith-dumps/g0/L00_norm.f32
    ...
    $ bash engine/tools/verify-dump.sh ; echo $?
    VERIFY|RESULT=PASS|204 files, 5 rows/tag, 9286428 B, md5 204/204
    0

### Layer 2 -- manifest + verifier

engine/tools/verify-dump.sh (new, 7045 B, md5 8de12db670afa962171dfe28f8874450)
reads G0-dump-manifest.txt (204 md5 entries) and checks:

1. manifest carries exactly 204 md5 entries
2. the directory holds exactly 204 files
3. md5sum -c passes for all 204  (byte-identical to the oracle record)
4. total bytes = 9,286,428 +- 1%
5. manifest.jsonl has 203 lines, parses, and every activation tag has 5 rows
   (logits 1 row); each *.f32 size must equal rows*cols*4 from the manifest
6. no *.f32 in the directory that manifest.jsonl does not describe

exit 0 = intact, 1 = polluted, 2 = cannot check.  Run against the corrupted
dump it produced 30 lines and exit 1, with the exact diagnosis:

    VERIFY|CHECK|md5=FAIL
    VERIFY|CHECK|total_bytes=FAIL|got=2667292 want=9286428 +-1%
    VERIFY|tag|embd|FAIL|rows=1 want=5
    VERIFY|tag|... 192 more bad tag(s)
    VERIFY|RESULT=FAIL|3 check(s) failed -- dump is polluted, DO NOT read this as a regression

### Layer 3 -- exclusive generation, --force required

engine/tools/rebuild-g0.sh (new, 3885 B, md5 52348ef6dde801b5abfad31e09a54061)

    guard 1  flock -w 600 /home/yu/ornith-dumps/.g0.lock
    guard 2  refuses if the dump exists and is non-empty unless --force
    guard 3  builds into mktemp staging, runs verify-dump.sh on it, and only
             then swaps it in; a failed run leaves the old dump untouched

Measured behaviour:

    $ bash engine/tools/rebuild-g0.sh
    REBUILD|lock=held|/home/yu/ornith-dumps/.g0.lock
    REBUILD|REFUSED|... already exists and is not empty -- pass --force
    exit=4

    $ flock .g0.lock -c 'sleep 6' &   then   rebuild-g0.sh --force
    real time 9 s  (6 s waiting for the lock + 3 s of work)  -> the lock serialises
    exit=0, dump intact afterwards

## 3. g2/g4 are gated, DUMP_INVALID instead of FAIL

engine/tools/gpu-selftest-guarded.sh (new, 4137 B, md5 4246c05bea9857f8edb6fb4a7fa6b496)
runs verify-dump.sh before handing g2/g4 to bin/gpu-selftest, and
engine/cuda/run_selftest.sh now calls it (line 49) instead of the raw binary.

On a polluted dump:

    SECTION|g2|pass=0|fail=0|status=DUMP_INVALID|note=G0 dump failed verify-dump.sh; skipped, not scored
    INFO|g0_gate=DUMP_INVALID|this is NOT a kernel regression -- rebuild with:
    INFO|g0_gate=DUMP_INVALID|  bash engine/tools/rebuild-g0.sh --force
    RESULT|DUMP_INVALID|every requested section needs the G0 dump; nothing was run
    exit=0        (a skip, not a FAIL)

--section g1,g2 on a polluted dump -> g2 skipped, g1 still runs.
No --section at all            -> g2,g4 skipped, --section g1,g3 is passed through.
--section g3 (not dump-backed) -> no gate, straight through.
ORNITH_DUMP_DIR pointing at a private /tmp scratch dump -> gate steps aside
with an INFO line (those dumps are not described by the g0 manifest).

## 4. Every path that can write g0, and whether it is closed

Six shipped binaries carry the dump writer (forward.c, `fopen(path, "wb"/"ab")`):
bin/ornith-run, cuda/bin/ornith-gpu, ornith-gpu2, ornith-gpu2.g30off,
ornith-gpu2.pageable, and gpu-selftest (links the object but only ever fopen's
"rb"; grepped, no writer call in selftest.cu / attn_selftest.cu).

The trap is not `--dump-dir`.  It is the ENV VAR: forward.c turns dumping on
whenever ORNITH_DUMP_DIR is set, and without --dump-all-tokens it rewrites one
row per tag.  So *any* run of any of those binaries inherits the trap from a
shell that exported ORNITH_DUMP_DIR.  That is how g0 died three times.

Found and closed:

| # | path | was | now |
|---|------|-----|-----|
| 1 | ornith-run --dump-dir /home/yu/ornith-dumps/g0 | free to overwrite | 0555 rejects the write |
| 2 | ornith-run with ORNITH_DUMP_DIR exported (no --dump-dir) | silently rewrote g0 | same, plus verify-dump.sh catches it |
| 3 | g39/step3.sh "regenerate the canonical 6-row G0 dump" via ornith-gpu2 + ORNITH_DUMP_DIR | this is a 1-row writer by construction, and it wrote g0 | block deleted; replaced by verify-dump.sh + a pointer to rebuild-g0.sh --force |
| 4 | g39/step2.sh -- BARE x3, 512K ladder, 16K prefill via ornith-gpu2 while ORNITH_DUMP_DIR=g0 | every one of them rewrote g0 | all three invocations now `env -u ORNITH_DUMP_DIR` |
| 5 | g37/step2.sh -- BARE x3 + ctx 131072/262144 + trim0 via ornith-gpu2 while ORNITH_DUMP_DIR=g0 | same | all four invocations now `env -u ORNITH_DUMP_DIR` |
| 6 | any future script | -- | 0555 + verify-dump.sh + rebuild-g0.sh --force + the run_selftest.sh gate |

Checked and NOT writers (safe as they are):
- engine/cuda/selftest.cu, attn_selftest.cu -- the two G30_G0_DUMP_DEFAULT
  hardcodes are read defaults (fopen "rb") for g2/g4, not write defaults.
- engine/cuda/run_sections.sh, engine/tests/dump_diff.py, run_g6_bisect.sh --
  they point at /tmp/dump-* and never at g0.
- g30_ss.sh, g30_final.sh -- export ORNITH_DUMP_DIR but only run gpu-selftest
  (reader); g30_final.sh explicitly unsets it.
- g8-scratch/engine/** -- a stale copy of the tree, uses /tmp/dump-g2.
- shell rc files: no ORNITH_DUMP_DIR export anywhere; no cron/at/systemd timer
  runs any of these binaries.

Not closed, by design, and stated honestly:
- root can still write through 0555.  So could a future `chmod -R u+w` on the
  directory.  rebuild-g0.sh does exactly that, which is why it re-applies 0555.
- A new script that exports ORNITH_DUMP_DIR and runs ornith-gpu2 will now be
  caught (verify-dump.sh + the gate), not prevented.  Only 0555 prevents.

## 5. Documentation

bench/G0-dump-manifest.txt (mirrored to /home/yu/orith-bench/G0-dump-manifest.txt,
md5 f0b355611c5f85962441618db4521574) now opens with a stamped G41 block:
sole authoritative source = CPU fp32 oracle; the exact generation command;
`bash engine/tools/verify-dump.sh` must exit 0; no process may overwrite it and
rebuilding needs --force; expected 204 files / 5 rows per tag / 9,286,428 B /
max_identity_err=0; and a one-paragraph explanation of the three accidents.
The 204 md5 lines are untouched and still verify.

## 6. g2 / g4 status

NOT RUN as the acceptance test: GPU is held by G40 (llama.cpp context bisect,
GPU1/GPU2 at 100%).  The command to run once a P100 window is free:

    cd /home/yu/orith-bench
    ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0 bash engine/tools/gpu-selftest-guarded.sh \
        /home/yu/models/ornith35b/ornith-q4.gguf --section g2
    # expect SECTION|g2|pass=9|fail=2   (the two known fp16-KV items)

    ORNITH_DUMP_DIR=/home/yu/ornith-dumps/g0 bash engine/tools/gpu-selftest-guarded.sh \
        /home/yu/models/ornith35b/ornith-q4.gguf --section g4
    # expect SECTION|g4|pass=46|fail=0

INCIDENT, reported at the time: while self-testing the DUMP_INVALID branch I
shipped a wrapper with an IFS bug that let a gated g2 through; it ran once at
01:01:35 and produced SECTION|g2|pass=9|fail=2.  That is the only GPU contact
in this ticket.  Side effect worth keeping: g2 still gave 9/11 against a copy
whose embd.f32 had been truncated to one row, so 9 of g2's 11 items do not
depend on the embd tensor, and the 9/11 expectation is robust.

## 7. Artefacts

    engine/tools/verify-dump.sh            7045 B  8de12db670afa962171dfe28f8874450
    engine/tools/rebuild-g0.sh             3885 B  52348ef6dde801b5abfad31e09a54061
    engine/tools/gpu-selftest-guarded.sh   4137 B  4246c05bea9857f8edb6fb4a7fa6b496
    G0-dump-manifest.txt (bench/)                   f0b355611c5f85962441618db4521574
    engine/cuda/run_selftest.sh                    line 49 now calls the gate
    /home/yu/g37/step2.sh, /home/yu/g39/step2.sh, /home/yu/g39/step3.sh
                                                   writers stripped (.g41bak kept)
    logs: $HOME/g41/rebuild-*.log, lock-a.log, lock-b.log, patch_writers.py

Scripts are ASCII, LF, no non-ASCII byte: verified byte-wise.
