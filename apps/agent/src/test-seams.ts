/**
 * Test seams and the release build.
 *
 * A few code paths read a `MANTHAN_TEST_*` variable so a test can point the CLI at a stand-in
 * engine, a small catalog, a loopback model origin or a short download stall window (see run-mode.ts
 * `testEngineUrl` / `testForceCaffeinate`, scripts/manthan-local-models.ts `localCatalog` / `modelOrigin`
 * and model-download.ts `stallPolicy`).
 * Each is also honoured only under `NODE_ENV=test`.
 *
 * The packed `manthan` binary must not contain them at all. Every release build
 * (scripts/build-manthan-public.ts, and the commercial pack) compiles with
 * `--define process.env.MANTHAN_BUILD_KIND="release"`, and every seam body sits inside
 *
 *     if (process.env.MANTHAN_BUILD_KIND !== "release") { ... }
 *
 * written out at the seam itself: the bundler folds that to `if (false) {}` and drops the body,
 * variable names included. (A constant imported from this module is not folded across modules,
 * so the condition is spelled at each site, not read from `TEST_SEAMS_ENABLED`.)
 * scripts/check-no-test-seams.ts fails the pack when any `MANTHAN_TEST_` name survives.
 *
 * `bun test` and `bun scripts/...` run without the define, so the seams work there as before.
 */

/** Value of `MANTHAN_BUILD_KIND` the release pack defines at compile time. */
export const RELEASE_BUILD_KIND = "release";

/** True outside the packed release binary (tests, `bun scripts/...`, dev). */
export const TEST_SEAMS_ENABLED: boolean = process.env.MANTHAN_BUILD_KIND !== RELEASE_BUILD_KIND;

/** Prefix every test-only variable shares; the pack check looks for it. */
export const TEST_SEAM_PREFIX = "MANTHAN_TEST_";
