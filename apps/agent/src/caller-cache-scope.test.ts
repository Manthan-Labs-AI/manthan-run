/**
 * Caller-scoped prompt cache (17 Dec 2026).
 *
 * The regression tests drive the agent's own slot path (scheduleSlot, beginSlotLease, planSlotForScope,
 * isolateSlotForScope, noteSlotKvScope, finishSlotRequest: the order handleJob uses) against a stand-in llama-server
 * that keeps llama.cpp b11146's slot semantics: a request pinned with `id_slot` reuses the longest common token prefix
 * with what the slot holds when `cache_prompt` is on (`cache_n`), and `POST /slots/<id>?action=erase` empties the slot.
 * cache_n > 0 for caller B on caller A's prefix is exactly the timing signal measured on CPU (0.011 s against 0.322 s).
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import {
  ANONYMOUS_CALLER_SCOPE,
  CALLER_SCOPE_RE,
  NO_REUSE_CALLER_SCOPE,
  cacheSaltField,
  callerScopeFault,
  callerScopeNoReuseLog,
  callerScopedMode,
  engineCacheRequest,
  eraseLlamaSlot,
  forgetSlotKvScope,
  isolateSlotForScope,
  jobCacheScope,
  noReuseCacheSalt,
  noteSlotKvScope,
  planSlotForScope,
  resetCallerCacheScopeForTests,
  resolveJobCacheScope,
  sharedCallerMachine,
  slotKvScopeOf,
  type CacheIsolationEngine,
  type SlotFetch,
} from "./caller-cache-scope";
import {
  beginSlotLease,
  finishSlotRequest,
  resetSlotOwnersForTests,
  scheduleSlot,
  SLOT_WAIT_SESSION,
} from "./slot-kv-guard";
import { sharedPrefixRuntimeKey } from "./shared-prefix-kv";

const ALICE = `cs1:${"a".repeat(32)}`;
const BOB = `cs1:${"b".repeat(32)}`;
const CAROL = `cs1:${"c".repeat(32)}`;

/** llama.cpp slot semantics that matter here (b11146 server-context.cpp: get_common_prefix, handle_slots_erase). */
class StandInLlama {
  slots = new Map<number, number[]>();
  erases: number[] = [];
  failErase = false;
  readonly url = "http://localhost:1";
  readonly fetch: SlotFetch = async (input: string) => {
    const u = new URL(input);
    const m = u.pathname.match(/^\/slots\/(\d+)$/);
    if (m && u.searchParams.get("action") === "erase") {
      if (this.failErase) return new Response("boom", { status: 500 });
      const id = Number(m[1]);
      this.erases.push(id);
      this.slots.set(id, []);
      return new Response(JSON.stringify({ id_slot: id, n_erased: 0 }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  complete(slot: number, tokens: number[], cachePrompt: boolean): number {
    const held = this.slots.get(slot) ?? [];
    let lcp = 0;
    if (cachePrompt) while (lcp < held.length && lcp < tokens.length && held[lcp] === tokens[lcp]) lcp++;
    this.slots.set(slot, [...tokens]);
    return lcp;
  }
}

/**
 * One job through the agent's slot path, in handleJob's order. Returns the engine's cache_n. `shared` is the machine
 * kind (handleJob: `sharedCallerMachine()`); the existing cases run as a private machine, the 29b rule.
 */
async function serve(
  llama: StandInLlama,
  job: { session: string; tokens: number[]; caller_scope?: unknown },
  parallel: number,
  shared = false,
): Promise<{ slot: number; cacheN: number; erased: boolean; cachePrompt: boolean | undefined }> {
  const decision = resolveJobCacheScope(job.caller_scope, { sharedMachine: shared });
  const scope = decision.scope;
  const picked = scheduleSlot({
    parallelSlots: parallel,
    sessionId: job.session,
    type: "main",
    callerScope: scope,
    kvScopeOf: slotKvScopeOf,
  });
  if (picked == null || picked === SLOT_WAIT_SESSION) throw new Error("no slot");
  const generation = beginSlotLease({
    slotId: picked.slotId,
    sessionId: job.session,
    type: "main",
    borrow: picked.borrow,
    now: Date.now(),
    reason: picked.reason,
  });
  const plan = planSlotForScope(picked.slotId, scope);
  const iso = await isolateSlotForScope({ llamaUrl: llama.url, slotId: picked.slotId, plan, fetchImpl: llama.fetch });
  noteSlotKvScope(picked.slotId, scope);
  const req = engineCacheRequest({ engine: "llamacpp", decision, cachePrompt: undefined, slotIsolationFailed: iso.failed });
  const cacheN = llama.complete(picked.slotId, job.tokens, req.cachePrompt !== false);
  finishSlotRequest({
    slotId: picked.slotId,
    sessionId: job.session,
    kind: "main",
    promptTokens: job.tokens.length,
    preservedMain: false,
    generation,
    borrow: picked.borrow,
  });
  return { slot: picked.slotId, cacheN, erased: iso.erased, cachePrompt: req.cachePrompt };
}

const range = (from: number, n: number) => Array.from({ length: n }, (_, i) => from + i);
/** The secret prefix X both callers send (system prompt + a file, say), then each caller's own suffix. */
const X = range(1000, 6000);

beforeEach(() => {
  resetSlotOwnersForTests();
  resetCallerCacheScopeForTests();
});
afterEach(() => {
  resetSlotOwnersForTests();
  resetCallerCacheScopeForTests();
});

describe("cross-caller reuse on a shared Mac (regression)", () => {
  test("the leak, as it is without scopes: B reuses A's prefix from the same slot", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "a-1", tokens: [...X, 1, 2, 3] }, 1);
    const b = await serve(llama, { session: "b-1", tokens: [...X, 7, 8] }, 1);
    // An API without caller_scope (or an agent before this change): B's first token comes from A's KV.
    expect(b.cacheN).toBe(X.length);
    expect(llama.erases).toEqual([]);
  });

  test("one slot: B gets nothing from A's prefix; the slot is erased on the caller switch", async () => {
    const llama = new StandInLlama();
    const a = await serve(llama, { session: "a-1", tokens: [...X, 1, 2, 3], caller_scope: ALICE }, 1);
    const b = await serve(llama, { session: "b-1", tokens: [...X, 7, 8], caller_scope: BOB }, 1);
    expect(b.slot).toBe(a.slot);
    expect(b.cacheN).toBe(0);
    expect(b.erased).toBe(true);
  });

  test("same caller keeps the cache: A's second turn reuses its whole first turn", async () => {
    const llama = new StandInLlama();
    const t1 = [...X, 1, 2, 3];
    await serve(llama, { session: "a-1", tokens: t1, caller_scope: ALICE }, 1);
    const t2 = await serve(llama, { session: "a-1", tokens: [...t1, 4, 5, 6], caller_scope: ALICE }, 1);
    expect(t2.cacheN).toBe(t1.length);
    expect(t2.erased).toBe(false);
    // And a new session of the same member still reuses the shared prefix it sent itself.
    const t3 = await serve(llama, { session: "a-2", tokens: [...X, 9], caller_scope: ALICE }, 1);
    expect(t3.cacheN).toBe(X.length);
  });

  test("two slots: alternating members each stay on their own warm slot", async () => {
    const llama = new StandInLlama();
    const a1 = [...X, 1];
    const b1 = [...X, 2];
    const ra1 = await serve(llama, { session: "a-1", tokens: a1, caller_scope: ALICE }, 2);
    const rb1 = await serve(llama, { session: "b-1", tokens: b1, caller_scope: BOB }, 2);
    expect(rb1.slot).not.toBe(ra1.slot);
    expect(rb1.cacheN).toBe(0);
    const ra2 = await serve(llama, { session: "a-1", tokens: [...a1, 3], caller_scope: ALICE }, 2);
    const rb2 = await serve(llama, { session: "b-1", tokens: [...b1, 4], caller_scope: BOB }, 2);
    expect(ra2.slot).toBe(ra1.slot);
    expect(ra2.cacheN).toBe(a1.length);
    expect(rb2.slot).toBe(rb1.slot);
    expect(rb2.cacheN).toBe(b1.length);
    // A new session of Bob goes to Bob's own slot (per-caller affinity), not Alice's older one.
    const rb3 = await serve(llama, { session: "b-2", tokens: [...X, 5], caller_scope: BOB }, 2);
    expect(rb3.slot).toBe(rb1.slot);
    expect(rb3.cacheN).toBe(X.length);
  });

  test("no own slot free: the LRU slot of another member is erased, never reused", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 2);
    await serve(llama, { session: "c-1", tokens: [...X, 2], caller_scope: CAROL }, 2);
    const b = await serve(llama, { session: "b-1", tokens: [...X, 3], caller_scope: BOB }, 2);
    expect(b.cacheN).toBe(0);
    expect(b.erased).toBe(true);
  });

  test("B sending A's session id does not get A's slot KV", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "shared-id", tokens: [...X, 1], caller_scope: ALICE }, 1);
    const b = await serve(llama, { session: "shared-id", tokens: [...X, 2], caller_scope: BOB }, 1);
    expect(b.cacheN).toBe(0);
  });

  test("an erase that fails sends cache_prompt=false: still no reuse", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 1);
    llama.failErase = true;
    const b = await serve(llama, { session: "b-1", tokens: [...X, 2], caller_scope: BOB }, 1);
    expect(b.erased).toBe(false);
    expect(b.cacheN).toBe(0);
  });

  test("a job without a scope after scoped mode runs as one anonymous caller", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 1);
    const anon = await serve(llama, { session: "x-1", tokens: [...X, 2] }, 1);
    expect(anon.cacheN).toBe(0);
    expect(slotKvScopeOf(anon.slot)).toBe(ANONYMOUS_CALLER_SCOPE);
    // A malformed scope is not trusted: it runs as the same anonymous caller (which shares only with itself),
    // so it may reuse the anonymous job's KV but never a member's.
    const bad = await serve(llama, { session: "x-2", tokens: [...X, 3], caller_scope: "org:acme|user:bob" }, 1);
    expect(bad.cacheN).toBe(X.length);
    expect(slotKvScopeOf(bad.slot)).toBe(ANONYMOUS_CALLER_SCOPE);
    const alice = await serve(llama, { session: "a-1", tokens: [...X, 4], caller_scope: ALICE }, 1);
    expect(alice.cacheN).toBe(0);
  });

  test("KV of unknown origin (startup, a pre-warm) is erased before the first scoped request", async () => {
    const llama = new StandInLlama();
    llama.slots.set(0, [...X]);
    const a = await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 1);
    expect(a.erased).toBe(true);
    expect(a.cacheN).toBe(0);
  });
});

describe("caller scope bookkeeping", () => {
  test("scoped mode latches only on a valid cs1 scope; before it nothing changes", () => {
    expect(jobCacheScope(undefined)).toBeNull();
    expect(jobCacheScope("not-a-scope")).toBeNull();
    expect(callerScopedMode()).toBe(false);
    expect(planSlotForScope(0, null)).toEqual({ erase: false, previous: null });
    expect(jobCacheScope(ALICE)).toBe(ALICE);
    expect(callerScopedMode()).toBe(true);
    expect(jobCacheScope(undefined)).toBe(ANONYMOUS_CALLER_SCOPE);
    expect(CALLER_SCOPE_RE.test(ANONYMOUS_CALLER_SCOPE)).toBe(false);
  });

  test("plan: own scope reuses, another or unknown erases; forget makes it unknown", () => {
    noteSlotKvScope(0, ALICE);
    expect(planSlotForScope(0, ALICE)).toEqual({ erase: false, previous: ALICE });
    expect(planSlotForScope(0, BOB)).toEqual({ erase: true, previous: ALICE });
    expect(planSlotForScope(1, BOB)).toEqual({ erase: true, previous: null });
    noteSlotKvScope(2, null);
    expect(planSlotForScope(2, ALICE).erase).toBe(true);
    forgetSlotKvScope(0);
    expect(slotKvScopeOf(0)).toBeNull();
  });

  test("eraseLlamaSlot posts action=erase and reports failures", async () => {
    const llama = new StandInLlama();
    llama.slots.set(3, [1, 2, 3]);
    expect((await eraseLlamaSlot(llama.url, 3, llama.fetch)).ok).toBe(true);
    expect(llama.slots.get(3)).toEqual([]);
    llama.failErase = true;
    const r = await eraseLlamaSlot(llama.url, 3, llama.fetch);
    expect(r.ok).toBe(false);
    expect(r.error).toContain("500");
    const thrown = await eraseLlamaSlot("http://localhost:1", 0, async () => {
      throw new Error("ECONNREFUSED");
    });
    expect(thrown).toEqual({ ok: false, error: "ECONNREFUSED" });
  });

  test("cache_salt for vLLM / SGLang / MLX: the scope, or no field at all", () => {
    expect(cacheSaltField(ALICE)).toEqual({ cache_salt: ALICE });
    expect(cacheSaltField(null)).toEqual({});
  });

  test("shared-prefix aux KV is keyed per caller; unscoped keys are unchanged", () => {
    const base = { modelId: "m", chatTemplate: "t", cacheTypeK: "q8_0", cacheTypeV: "q8_0", ctx: 32768 };
    const plain = sharedPrefixRuntimeKey(base);
    expect(sharedPrefixRuntimeKey({ ...base, callerScope: null })).toBe(plain);
    const a = sharedPrefixRuntimeKey({ ...base, callerScope: ALICE });
    const b = sharedPrefixRuntimeKey({ ...base, callerScope: BOB });
    expect(a).not.toBe(b);
    expect(a).not.toBe(plain);
    expect(sharedPrefixRuntimeKey({ ...base, callerScope: ALICE })).toBe(a);
  });

  test("scheduler without a scope is exactly today's rule", () => {
    noteSlotKvScope(0, ALICE);
    // Empty slots in order, scope ignored.
    const unscoped = scheduleSlot({ parallelSlots: 2, sessionId: "s", type: "main" });
    expect(scheduleSlot({ parallelSlots: 2, sessionId: "s", type: "main", callerScope: null, kvScopeOf: slotKvScopeOf })).toEqual(
      unscoped,
    );
    expect(unscoped).toEqual({ slotId: 0, reason: "empty_slot", borrow: false });
  });
});

describe("handleJob uses the scoped path", () => {
  // The regression tests above drive the same functions in handleJob's order; this pins that handleJob calls them.
  test("index.ts wires scope, scheduling, erase, bookkeeping and cache_salt", async () => {
    const src = await Bun.file(new URL("./index.ts", import.meta.url)).text();
    expect(src).toContain(
      "const cacheDecision = resolveJobCacheScope(job.caller_scope, { sharedMachine: sharedCallerMachine() });",
    );
    expect(src).toContain("const cacheScope = cacheDecision.scope;");
    expect(src).toContain("const noCacheReuse = cacheDecision.noReuse;");
    expect(src.match(/callerScope: llamaCppSlotKv \? cacheScope : null,\n\s+kvScopeOf: slotKvScopeOf,/g)?.length).toBe(2);
    expect(src).toContain("planSlotForScope(preferredSlot, cacheScope)");
    expect(src).toContain("isolateSlotForScope({ llamaUrl, slotId: preferredSlot, plan: slotScopePlan })");
    expect(src).toMatch(/\.\.\.engineCacheRequest\(\{\s+engine: cacheEngine,\s+decision: cacheDecision,\s+cachePrompt,\s+slotIsolationFailed,\s+\}\)/);
    expect(src).toContain("if (slotIsolationFailed || noCacheReuse) cachePrompt = false;");
    // A no-reuse job reads and writes no shared-prefix or base-prefix file.
    expect(src).toContain("const sharedPrefixForJob = sharedPrefixKvEnabled() && !noCacheReuse;");
    expect(src.match(/sharedPrefixKvEnabled\(\)/g)?.length).toBe(2);
    expect(src).toMatch(/basePrefixCacheEnabled\(\) &&\s+!noCacheReuse &&/);
    expect(src).toContain("console.warn(callerScopeNoReuseLog(");
    // vLLM / SGLang bodies drop llama-only fields (cache_prompt, id_slot) but keep cache_salt.
    expect(src).toContain("Object.assign(body, cacheSaltField(opts?.cacheSalt ?? null));");
    expect(src).not.toContain("delete body.cache_salt");
    expect(src).toContain("Object.assign(body, cacheSaltField(opts?.cacheSalt ?? null));");
    expect(src).toContain("callerScope: cacheScope,");
  });
});

describe("fail-safe on a shared machine: no valid scope, no reuse (17 Dec 2026)", () => {
  const SHARED = true;

  test("missing scope after a member: slot erased, cache_prompt=false, B reuses nothing, slot left unknown", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 1, SHARED);
    const anon = await serve(llama, { session: "x-1", tokens: [...X, 2] }, 1, SHARED);
    expect(anon.erased).toBe(true);
    expect(anon.cachePrompt).toBe(false);
    expect(anon.cacheN).toBe(0);
    expect(slotKvScopeOf(anon.slot)).toBeNull();
    // Alice comes back to a slot that held the anonymous prompt: erased again, nothing of it is reused.
    const alice = await serve(llama, { session: "a-1", tokens: [...X, 3], caller_scope: ALICE }, 1, SHARED);
    expect(alice.erased).toBe(true);
    expect(alice.cacheN).toBe(0);
  });

  test("missing scope before any scoped job: still no reuse, and two anonymous jobs share nothing", async () => {
    const llama = new StandInLlama();
    llama.slots.set(0, [...X]); // KV of unknown origin (a pre-warm, an earlier agent run)
    const first = await serve(llama, { session: "x-1", tokens: [...X, 1] }, 1, SHARED);
    expect(first.cacheN).toBe(0);
    expect(first.erased).toBe(true);
    expect(callerScopedMode()).toBe(false);
    const second = await serve(llama, { session: "x-1", tokens: [...X, 1, 2] }, 1, SHARED);
    expect(second.cacheN).toBe(0);
    expect(second.cachePrompt).toBe(false);
  });

  test("malformed and unknown-version scopes are treated as missing", async () => {
    for (const bad of ["org:acme|user:bob", `cs1:${"A".repeat(32)}`, `cs1:${"a".repeat(31)}`, `cs2:${"a".repeat(32)}`, 42, {}]) {
      resetSlotOwnersForTests();
      resetCallerCacheScopeForTests();
      const llama = new StandInLlama();
      await serve(llama, { session: "a-1", tokens: [...X, 1], caller_scope: ALICE }, 1, SHARED);
      const r = await serve(llama, { session: "a-1", tokens: [...X, 1, 2], caller_scope: bad }, 1, SHARED);
      expect(r.cacheN).toBe(0);
      expect(r.cachePrompt).toBe(false);
    }
  });

  test("two slots: a no-reuse job never lands on a member's warm slot without erasing it", async () => {
    const llama = new StandInLlama();
    const a1 = [...X, 1];
    const ra = await serve(llama, { session: "a-1", tokens: a1, caller_scope: ALICE }, 2, SHARED);
    const anon = await serve(llama, { session: "x-1", tokens: [...X, 2] }, 2, SHARED);
    expect(anon.cacheN).toBe(0);
    // The anonymous job took the empty slot; Alice's slot and reuse are untouched.
    expect(anon.slot).not.toBe(ra.slot);
    const ra2 = await serve(llama, { session: "a-1", tokens: [...a1, 3], caller_scope: ALICE }, 2, SHARED);
    expect(ra2.slot).toBe(ra.slot);
    expect(ra2.cacheN).toBe(a1.length);
  });

  test("valid scopes on a shared machine behave exactly as on a private one", async () => {
    const llama = new StandInLlama();
    const t1 = [...X, 1];
    await serve(llama, { session: "a-1", tokens: t1, caller_scope: ALICE }, 1, SHARED);
    const t2 = await serve(llama, { session: "a-1", tokens: [...t1, 2], caller_scope: ALICE }, 1, SHARED);
    expect(t2.cacheN).toBe(t1.length);
    expect(t2.cachePrompt).toBeUndefined();
    const b = await serve(llama, { session: "b-1", tokens: [...X, 3], caller_scope: BOB }, 1, SHARED);
    expect(b.cacheN).toBe(0);
  });

  test("private machine keeps the earlier rule: before scoped mode an unscoped job reuses as today", async () => {
    const llama = new StandInLlama();
    await serve(llama, { session: "x-1", tokens: [...X, 1] }, 1, false);
    const again = await serve(llama, { session: "x-2", tokens: [...X, 2] }, 1, false);
    expect(again.cacheN).toBe(X.length);
    expect(again.erased).toBe(false);
    expect(again.cachePrompt).toBeUndefined();
  });
});

describe("fail-safe decision and per-engine request fields", () => {
  test("scope faults", () => {
    expect(callerScopeFault(ALICE)).toBeNull();
    expect(callerScopeFault(undefined)).toBe("missing");
    expect(callerScopeFault(null)).toBe("missing");
    expect(callerScopeFault("")).toBe("missing");
    expect(callerScopeFault(`cs2:${"a".repeat(32)}`)).toBe("unknown_version");
    expect(callerScopeFault(`cs10:x`)).toBe("unknown_version");
    expect(callerScopeFault(`cs1:${"a".repeat(31)}`)).toBe("malformed");
    expect(callerScopeFault("cs1:anonymous")).toBe("malformed");
    expect(callerScopeFault(7)).toBe("malformed");
  });

  test("shared machine: connected and not --no-share; unset counts as shared (org GPU machines)", () => {
    expect(sharedCallerMachine({ MANTHAN_ENTERPRISE_SHARED: "1" })).toBe(true);
    expect(sharedCallerMachine({})).toBe(true);
    expect(sharedCallerMachine({ MANTHAN_ENTERPRISE_ID: "ent_x" })).toBe(true);
    expect(sharedCallerMachine({ MANTHAN_ENTERPRISE_SHARED: "0" })).toBe(false);
    expect(sharedCallerMachine({ MANTHAN_ENTERPRISE_SHARED: "false" })).toBe(false);
    expect(sharedCallerMachine({ MANTHAN_MODE: "local" })).toBe(false);
    expect(sharedCallerMachine({ MANTHAN_MODE: "local", MANTHAN_ENTERPRISE_SHARED: "1" })).toBe(false);
  });

  test("resolveJobCacheScope: shared no-reuse, private anonymous latch", () => {
    expect(resolveJobCacheScope(undefined, { sharedMachine: true })).toEqual({
      scope: NO_REUSE_CALLER_SCOPE,
      noReuse: true,
      fault: "missing",
    });
    expect(resolveJobCacheScope(undefined, { sharedMachine: false })).toEqual({ scope: null, noReuse: false, fault: "missing" });
    expect(resolveJobCacheScope(ALICE, { sharedMachine: true })).toEqual({ scope: ALICE, noReuse: false, fault: null });
    expect(resolveJobCacheScope(undefined, { sharedMachine: false })).toEqual({
      scope: ANONYMOUS_CALLER_SCOPE,
      noReuse: false,
      fault: "missing",
    });
    // A no-reuse job never records an owner for its slot.
    noteSlotKvScope(0, NO_REUSE_CALLER_SCOPE);
    expect(slotKvScopeOf(0)).toBeNull();
    expect(planSlotForScope(0, NO_REUSE_CALLER_SCOPE).erase).toBe(true);
  });

  const scoped = { scope: ALICE, noReuse: false, fault: null } as const;
  const noReuse = { scope: NO_REUSE_CALLER_SCOPE, noReuse: true, fault: "missing" } as const;
  const unscoped = { scope: null, noReuse: false, fault: null } as const;
  const fixedSalt = () => "cs1:nr-test";

  test("llama.cpp: never a salt; cache_prompt off for a no-reuse job or after a failed erase", () => {
    const e: CacheIsolationEngine = "llamacpp";
    expect(engineCacheRequest({ engine: e, decision: scoped, cachePrompt: undefined, slotIsolationFailed: false })).toEqual({
      cachePrompt: undefined,
      cacheSalt: undefined,
    });
    expect(engineCacheRequest({ engine: e, decision: scoped, cachePrompt: true, slotIsolationFailed: true })).toEqual({
      cachePrompt: false,
      cacheSalt: undefined,
    });
    expect(engineCacheRequest({ engine: e, decision: noReuse, cachePrompt: true, slotIsolationFailed: false })).toEqual({
      cachePrompt: false,
      cacheSalt: undefined,
    });
    expect(engineCacheRequest({ engine: e, decision: unscoped, cachePrompt: true, slotIsolationFailed: false })).toEqual({
      cachePrompt: true,
      cacheSalt: undefined,
    });
  });

  for (const e of ["vllm", "sglang", "mlx"] as const) {
    test(`${e}: the scope as cache_salt; a no-reuse job gets a fresh salt and cache_prompt=false`, () => {
      expect(engineCacheRequest({ engine: e, decision: scoped, cachePrompt: undefined, slotIsolationFailed: false })).toEqual({
        cachePrompt: undefined,
        cacheSalt: ALICE,
      });
      expect(
        engineCacheRequest({ engine: e, decision: noReuse, cachePrompt: true, slotIsolationFailed: false, salt: fixedSalt }),
      ).toEqual({ cachePrompt: false, cacheSalt: "cs1:nr-test" });
      // Unscoped (private machine, old API): body exactly as before the change.
      expect(engineCacheRequest({ engine: e, decision: unscoped, cachePrompt: undefined, slotIsolationFailed: false })).toEqual({
        cachePrompt: undefined,
        cacheSalt: undefined,
      });
      // The request body the agent builds from it (streamCompletion: cache_prompt + cacheSaltField).
      const r = engineCacheRequest({ engine: e, decision: noReuse, cachePrompt: undefined, slotIsolationFailed: false });
      const body = { cache_prompt: r.cachePrompt !== false, ...cacheSaltField(r.cacheSalt ?? null) };
      expect(body.cache_prompt).toBe(false);
      expect(body.cache_salt).toMatch(/^cs1:nr-[0-9a-f]{32}$/);
    });
  }

  test("no-reuse salts are fresh per request and pass vLLM's cache_salt validation", () => {
    const seen = new Set<string>();
    for (let i = 0; i < 200; i++) seen.add(noReuseCacheSalt());
    expect(seen.size).toBe(200);
    for (const salt of [...seen, ALICE]) {
      // vllm 0.34.0 entrypoints/generate/base/protocol.py validate_cache_salt: non-empty, <= 128, no '@' '/' '\\' NUL.
      expect(salt.length).toBeGreaterThan(0);
      expect(salt.length).toBeLessThanOrEqual(128);
      expect(/[@/\\\0]/.test(salt)).toBe(false);
      expect(CALLER_SCOPE_RE.test(salt) && salt !== ALICE).toBe(false);
    }
  });

  test("the warning line names the job and reason only, never the scope value", () => {
    const line = callerScopeNoReuseLog({ jobId: "job-1", fault: "malformed", runtime: "llamacpp" });
    const parsed = JSON.parse(line) as Record<string, unknown>;
    expect(parsed.event).toBe("caller_scope_no_reuse");
    expect(parsed.job_id).toBe("job-1");
    expect(parsed.reason).toBe("malformed");
    expect(Object.keys(parsed).sort()).toEqual(["event", "job_id", "note", "reason", "runtime"]);
  });
});
