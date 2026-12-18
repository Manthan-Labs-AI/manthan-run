/**
 * Manthan Remote M2: end-to-end encryption between a paired phone (browser) and the owner's Mac.
 *
 * WebCrypto only (X25519, HKDF-SHA-256, HMAC-SHA-256, AES-256-GCM): the same file runs in Bun (the Mac's
 * `manthan remote`, tests) and in the browser (the console's Remote page). No imports, no packages.
 *
 * Keys
 * - Host static key Hs (the Mac, 0600 file under <data>/remote/), device static key Ds (the phone's
 *   browser, non-extractable CryptoKey in IndexedDB). Public halves are pinned at pairing.
 * - Pairing secret ps: 128 random bits, shown only on the Mac's screen inside the pairing code, single use,
 *   5 minutes. The relay sees the pairing id, never ps.
 *
 * Pairing (design doc 4.2, transcript authentication; owner confirms on both sides)
 *   phone -> Mac  join      {deviceId, devicePub, label, mac1 = HMAC(ps, "join" | ids | keys)}
 *   Mac   -> phone challenge {hostPub, machineId, mac2 = HMAC(ps, "host" | T)}   T = SHA-256 transcript
 *   both show SAS = 6 digits of HMAC(ps, "sas" | T); the owner types y on the Mac, taps "codes match" on the phone
 *   Mac   -> phone done      {mac3 = HMAC(ps, "done" | T)}
 * A relay that swaps either public key fails mac1 or mac2 (it does not know ps).
 *
 * Channel (one per phone connection; Noise KK shape: both statics known, fresh ephemerals)
 *   phone -> Mac  init {deviceId, ep}
 *   Mac   -> phone resp {eh, confirm = AEAD(k_h2p, 0, "manthan-remote-ok")}
 *   ikm = DH(Ep,Eh) | DH(Ep,Hs) | DH(Ds,Eh); th = SHA-256(protocol | machineId | deviceId | Hs | Ds | Ep | Eh)
 *   k_p2h | k_h2p = HKDF-SHA-256(ikm, salt = th, info = protocol), 2 x 32 bytes
 * The Mac is authenticated by `confirm` (needs Hs), the phone by its first frame (needs Ds). Forward secret
 * (ephemerals per connection). Every frame: AES-256-GCM, 96-bit nonce = per-direction counter (strictly
 * increasing, so a replayed, dropped or reordered frame fails), AAD = th, plaintext padded to size buckets.
 */

export const REMOTE_E2E_PROTOCOL = "manthan-remote-e2e-v1";
export const PAIR_PROTOCOL = "manthan-remote-pair-v1";
export const PAIRING_TTL_MS = 5 * 60_000;
const PAD_BUCKETS = [256, 1024, 4096, 16384, 65536];
/** Largest plaintext one frame may carry (the relay caps frames too). */
export const MAX_PLAINTEXT_BYTES = 3 * 1024 * 1024;

const te = new TextEncoder();
const td = new TextDecoder();
const subtle = (): SubtleCrypto => globalThis.crypto.subtle;

export class E2eError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "E2eError";
  }
}

// ------------------------------------------------------------------------------------------------
// Bytes
// ------------------------------------------------------------------------------------------------

/** A Uint8Array backed by a plain ArrayBuffer (what WebCrypto's BufferSource accepts everywhere). */
export type Bytes = Uint8Array<ArrayBuffer>;

export function bytes(n: number): Bytes {
  return new Uint8Array(new ArrayBuffer(n));
}

export function concat(...parts: Uint8Array[]): Bytes {
  const out = bytes(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export function utf8(s: string): Bytes {
  const raw = te.encode(s);
  const out = bytes(raw.length);
  out.set(raw);
  return out;
}

export function randomBytes(n: number): Bytes {
  const out = bytes(n);
  globalThis.crypto.getRandomValues(out);
  return out;
}

export function b64(u: Uint8Array): string {
  let s = "";
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
  return btoa(s);
}

export function unb64(s: string): Bytes {
  if (typeof s !== "string" || !/^[A-Za-z0-9+/]*={0,2}$/.test(s)) throw new E2eError("bad base64");
  const bin = atob(s);
  const out = bytes(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function hex(u: Uint8Array): string {
  return Array.from(u, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Constant-time comparison of two byte strings. */
export function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let x = 0;
  for (let i = 0; i < a.length; i++) x |= a[i]! ^ b[i]!;
  return x === 0;
}

/** Length-prefixed parts, so no two different part lists hash or MAC the same. */
function framed(...parts: (string | Uint8Array)[]): Bytes {
  const chunks: Uint8Array[] = [];
  for (const p of parts) {
    const u = typeof p === "string" ? utf8(p) : p;
    const len = bytes(4);
    new DataView(len.buffer).setUint32(0, u.length);
    chunks.push(len, u);
  }
  return concat(...chunks);
}

async function sha256(data: Bytes): Promise<Bytes> {
  return new Uint8Array(await subtle().digest("SHA-256", data));
}

async function hmac(key: Bytes, data: Bytes): Promise<Bytes> {
  const k = await subtle().importKey("raw", key, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return new Uint8Array(await subtle().sign("HMAC", k, data));
}

// ------------------------------------------------------------------------------------------------
// X25519 keys
// ------------------------------------------------------------------------------------------------

export type StaticKey = { privateKey: CryptoKey; publicRaw: Bytes };

/** A new X25519 key pair. The private half is non-extractable unless the caller must store it (the Mac's 0600 file). */
export async function generateStaticKey(extractable = false): Promise<StaticKey> {
  const kp = (await subtle().generateKey({ name: "X25519" }, extractable, ["deriveBits"])) as CryptoKeyPair;
  return { privateKey: kp.privateKey, publicRaw: new Uint8Array(await subtle().exportKey("raw", kp.publicKey)) };
}

export async function exportPrivatePkcs8(k: StaticKey): Promise<Bytes> {
  return new Uint8Array(await subtle().exportKey("pkcs8", k.privateKey));
}

export async function importStaticKey(pkcs8: Bytes, publicRaw: Bytes): Promise<StaticKey> {
  const privateKey = await subtle().importKey("pkcs8", pkcs8, { name: "X25519" }, false, ["deriveBits"]);
  return { privateKey, publicRaw };
}

async function dh(priv: CryptoKey, pubRaw: Bytes): Promise<Bytes> {
  if (pubRaw.length !== 32) throw new E2eError("bad public key");
  const pub = await subtle().importKey("raw", pubRaw, { name: "X25519" }, true, []);
  const out = new Uint8Array(await subtle().deriveBits({ name: "X25519", public: pub }, priv, 256));
  // An all-zero result means a low-order public key: refuse it (RFC 7748 section 6.1).
  if (out.every((b) => b === 0)) throw new E2eError("bad public key");
  return out;
}

// ------------------------------------------------------------------------------------------------
// Pairing
// ------------------------------------------------------------------------------------------------

const B32 = "ABCDEFGHJKMNPQRSTVWXYZ0123456789"; // no I, L, O, U: easy to read and type

function base32(u: Uint8Array): string {
  let bits = 0;
  let value = 0;
  let out = "";
  for (const b of u) {
    value = (value << 8) | b;
    bits += 8;
    while (bits >= 5) {
      out += B32[(value >>> (bits - 5)) & 31];
      bits -= 5;
    }
  }
  if (bits > 0) out += B32[(value << (5 - bits)) & 31];
  return out;
}

function unbase32(s: string, n: number): Bytes | null {
  const clean = s.toUpperCase().replace(/[\s-]/g, "").replace(/O/g, "0").replace(/[IL]/g, "1");
  const out = bytes(n);
  let bits = 0;
  let value = 0;
  let o = 0;
  for (const ch of clean) {
    const v = B32.indexOf(ch);
    if (v < 0) return null;
    value = (value << 5) | v;
    bits += 5;
    if (bits >= 8) {
      if (o >= n) return null;
      out[o++] = (value >>> (bits - 8)) & 0xff;
      bits -= 8;
    }
  }
  return o === n ? out : null;
}

const PAIR_ID_BYTES = 6;
const PAIR_SECRET_BYTES = 16;

export type PairingSecret = { pairingId: string; secret: Bytes };

export function newPairingSecret(): PairingSecret {
  return { pairingId: hex(randomBytes(PAIR_ID_BYTES)), secret: randomBytes(PAIR_SECRET_BYTES) };
}

/** The code the Mac shows (36 characters in groups of 4): pairing id and the 128-bit secret. */
export function formatPairingCode(p: PairingSecret): string {
  const raw = concat(unhex(p.pairingId), p.secret);
  return (base32(raw).match(/.{1,4}/g) ?? []).join("-");
}

export function parsePairingCode(code: string): PairingSecret | null {
  const raw = unbase32(code, PAIR_ID_BYTES + PAIR_SECRET_BYTES);
  if (!raw) return null;
  return { pairingId: hex(raw.subarray(0, PAIR_ID_BYTES)), secret: raw.slice(PAIR_ID_BYTES) };
}

function unhex(s: string): Bytes {
  const out = bytes(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.slice(i * 2, i * 2 + 2), 16);
  return out;
}

export type PairJoin = { deviceId: string; devicePub: string; label: string; mac: string };
export type PairChallenge = { step: "challenge"; machineId: string; hostPub: string; mac: string };
export type PairDone = { step: "done"; mac: string } | { step: "refused"; reason: string };

export const DEVICE_ID_RE = /^d_[A-Za-z0-9_-]{8,40}$/;
export const MACHINE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
export const PAIRING_ID_RE = /^[0-9a-f]{12}$/;

export function cleanLabel(label: string): string {
  return String(label || "")
    .replace(/[^\p{L}\p{N} ._()'-]/gu, "")
    .trim()
    .slice(0, 40) || "Phone";
}

async function joinMac(p: PairingSecret, j: Omit<PairJoin, "mac">): Promise<Bytes> {
  return hmac(p.secret, framed(PAIR_PROTOCOL, "join", p.pairingId, j.deviceId, j.devicePub, j.label));
}

async function pairTranscript(p: PairingSecret, machineId: string, hostPub: string, j: Omit<PairJoin, "mac">): Promise<Bytes> {
  return sha256(framed(PAIR_PROTOCOL, p.pairingId, machineId, hostPub, j.deviceId, j.devicePub, j.label));
}

/** Six digits both screens show; the owner compares them (catches a photographed code raced by someone else). */
export async function sasCode(p: PairingSecret, transcript: Bytes): Promise<string> {
  const m = await hmac(p.secret, framed("sas", transcript));
  const n = new DataView(m.buffer).getUint32(0) % 1_000_000;
  const s = String(n).padStart(6, "0");
  return `${s.slice(0, 3)} ${s.slice(3)}`;
}

/** Phone: the join message for a pairing code. */
export async function phonePairJoin(p: PairingSecret, device: { deviceId: string; publicRaw: Bytes; label: string }): Promise<PairJoin> {
  const j = { deviceId: device.deviceId, devicePub: b64(device.publicRaw), label: cleanLabel(device.label) };
  return { ...j, mac: b64(await joinMac(p, j)) };
}

/** Mac: checks a join against the secret it showed; returns the challenge and the SAS, or null when it does not verify. */
export async function hostPairChallenge(
  p: PairingSecret,
  host: { machineId: string; publicRaw: Bytes },
  join: PairJoin,
): Promise<{ challenge: PairChallenge; sas: string; transcript: Bytes } | null> {
  if (!DEVICE_ID_RE.test(join.deviceId) || cleanLabel(join.label) !== join.label) return null;
  let devicePub: Bytes;
  let mac: Bytes;
  try {
    devicePub = unb64(join.devicePub);
    mac = unb64(join.mac);
  } catch {
    return null;
  }
  if (devicePub.length !== 32) return null;
  const j = { deviceId: join.deviceId, devicePub: join.devicePub, label: join.label };
  if (!bytesEqual(mac, await joinMac(p, j))) return null;
  const hostPub = b64(host.publicRaw);
  const transcript = await pairTranscript(p, host.machineId, hostPub, j);
  const challenge: PairChallenge = { step: "challenge", machineId: host.machineId, hostPub, mac: b64(await hmac(p.secret, framed("host", transcript))) };
  return { challenge, sas: await sasCode(p, transcript), transcript };
}

export async function hostPairDone(p: PairingSecret, transcript: Bytes): Promise<PairDone> {
  return { step: "done", mac: b64(await hmac(p.secret, framed("done", transcript))) };
}

/** Phone: checks the Mac's challenge; returns the SAS and the transcript, or null (wrong Mac, or a relay swapped a key). */
export async function phoneCheckChallenge(p: PairingSecret, join: PairJoin, c: PairChallenge): Promise<{ sas: string; transcript: Bytes; hostPub: Bytes } | null> {
  if (c?.step !== "challenge" || !MACHINE_ID_RE.test(String(c.machineId))) return null;
  let hostPub: Bytes;
  try {
    hostPub = unb64(c.hostPub);
    if (hostPub.length !== 32) return null;
    const transcript = await pairTranscript(p, c.machineId, c.hostPub, { deviceId: join.deviceId, devicePub: join.devicePub, label: join.label });
    if (!bytesEqual(unb64(c.mac), await hmac(p.secret, framed("host", transcript)))) return null;
    return { sas: await sasCode(p, transcript), transcript, hostPub };
  } catch {
    return null;
  }
}

export async function phoneCheckDone(p: PairingSecret, transcript: Bytes, d: PairDone): Promise<boolean> {
  if (d?.step !== "done") return false;
  try {
    return bytesEqual(unb64(d.mac), await hmac(p.secret, framed("done", transcript)));
  } catch {
    return false;
  }
}

// ------------------------------------------------------------------------------------------------
// Channel
// ------------------------------------------------------------------------------------------------

export type ChannelInit = { kind: "init"; v: 1; deviceId: string; ep: string };
export type ChannelResp = { kind: "resp"; v: 1; eh: string; confirm: string };

function padBucket(n: number): number {
  for (const b of PAD_BUCKETS) if (n <= b) return b;
  return Math.ceil(n / 65536) * 65536;
}

function iv(counter: number): Bytes {
  const out = bytes(12);
  const v = new DataView(out.buffer);
  v.setUint32(4, Math.floor(counter / 0x1_0000_0000));
  v.setUint32(8, counter >>> 0);
  return out;
}

/**
 * One direction-keyed AES-256-GCM channel. Frames are sealed and opened strictly in order; any failure
 * (tamper, replay, drop, reorder, wrong key) throws, and the caller closes the connection.
 */
export class E2eChannel {
  private sendCounter = 0;
  private recvCounter = 0;
  private broken = false;

  constructor(
    private readonly sendKey: CryptoKey,
    private readonly recvKey: CryptoKey,
    private readonly aad: Bytes,
    /** The first counter used for sending (the Mac's confirm uses 0, so its frames start at 1). */
    firstSend = 0,
    firstRecv = 0,
  ) {
    this.sendCounter = firstSend;
    this.recvCounter = firstRecv;
  }

  async sealBytes(plain: Uint8Array): Promise<string> {
    if (this.broken) throw new E2eError("channel closed");
    if (plain.length > MAX_PLAINTEXT_BYTES) throw new E2eError("frame too large");
    const body = bytes(padBucket(plain.length + 4));
    new DataView(body.buffer).setUint32(0, plain.length);
    body.set(plain, 4);
    const ct = new Uint8Array(await subtle().encrypt({ name: "AES-GCM", iv: iv(this.sendCounter++), additionalData: this.aad }, this.sendKey, body));
    return b64(ct);
  }

  async openBytes(ct64: string): Promise<Bytes> {
    if (this.broken) throw new E2eError("channel closed");
    try {
      const pt = new Uint8Array(await subtle().decrypt({ name: "AES-GCM", iv: iv(this.recvCounter), additionalData: this.aad }, this.recvKey, unb64(ct64)));
      const len = new DataView(pt.buffer).getUint32(0);
      if (len > pt.length - 4) throw new E2eError("bad padding");
      this.recvCounter++;
      return pt.slice(4, 4 + len);
    } catch {
      this.broken = true;
      throw new E2eError("frame failed to decrypt (tampered, replayed, reordered or wrong key)");
    }
  }

  seal(msg: unknown): Promise<string> {
    return this.sealBytes(utf8(JSON.stringify(msg)));
  }

  async open(ct64: string): Promise<unknown> {
    return JSON.parse(td.decode(await this.openBytes(ct64)));
  }
}

async function channelKeys(ikm: Bytes, th: Bytes): Promise<{ p2h: CryptoKey; h2p: CryptoKey }> {
  const base = await subtle().importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  const okm = new Uint8Array(await subtle().deriveBits({ name: "HKDF", hash: "SHA-256", salt: th, info: utf8(REMOTE_E2E_PROTOCOL) }, base, 512));
  const p2h = await subtle().importKey("raw", okm.slice(0, 32), "AES-GCM", false, ["encrypt", "decrypt"]);
  const h2p = await subtle().importKey("raw", okm.slice(32), "AES-GCM", false, ["encrypt", "decrypt"]);
  okm.fill(0);
  ikm.fill(0);
  return { p2h, h2p };
}

const CONFIRM = "manthan-remote-ok";

type ChannelCtx = { machineId: string; deviceId: string; hostPub: Bytes; devicePub: Bytes };

function channelTranscript(c: ChannelCtx, ep: Bytes, eh: Bytes): Promise<Bytes> {
  return sha256(framed(REMOTE_E2E_PROTOCOL, c.machineId, c.deviceId, c.hostPub, c.devicePub, ep, eh));
}

/** Phone: starts a channel to a paired Mac. Send `init`, then pass the Mac's `resp` to `finish`. */
export async function phoneChannelStart(device: StaticKey, ctx: { machineId: string; deviceId: string; hostPub: Bytes }) {
  const e = await generateStaticKey(false);
  const init: ChannelInit = { kind: "init", v: 1, deviceId: ctx.deviceId, ep: b64(e.publicRaw) };
  return {
    init,
    async finish(resp: ChannelResp): Promise<E2eChannel> {
      if (resp?.kind !== "resp" || resp.v !== 1) throw new E2eError("bad handshake reply");
      const eh = unb64(resp.eh);
      const c = { ...ctx, devicePub: device.publicRaw };
      const ikm = concat(await dh(e.privateKey, eh), await dh(e.privateKey, ctx.hostPub), await dh(device.privateKey, eh));
      const th = await channelTranscript(c, e.publicRaw, eh);
      const k = await channelKeys(ikm, th);
      const ch = new E2eChannel(k.p2h, k.h2p, th, 0, 0);
      let ok = false;
      try {
        ok = td.decode(await ch.openBytes(resp.confirm)) === CONFIRM;
      } catch {
        ok = false;
      }
      if (!ok) throw new E2eError("this is not the paired Mac (handshake did not verify)");
      return ch;
    },
  };
}

/** Mac: answers a phone's init for a pinned device. The phone proves its key with its first frame. */
export async function hostChannelRespond(host: StaticKey, ctx: { machineId: string; deviceId: string; devicePub: Bytes }, init: ChannelInit): Promise<{ resp: ChannelResp; channel: E2eChannel }> {
  if (init?.kind !== "init" || init.v !== 1 || init.deviceId !== ctx.deviceId) throw new E2eError("bad handshake");
  const ep = unb64(init.ep);
  const e = await generateStaticKey(false);
  const c = { ...ctx, hostPub: host.publicRaw };
  const ikm = concat(await dh(e.privateKey, ep), await dh(host.privateKey, ep), await dh(e.privateKey, ctx.devicePub));
  const th = await channelTranscript(c, ep, e.publicRaw);
  const k = await channelKeys(ikm, th);
  const channel = new E2eChannel(k.h2p, k.p2h, th, 0, 0);
  const confirm = await channel.sealBytes(utf8(CONFIRM));
  return { resp: { kind: "resp", v: 1, eh: b64(e.publicRaw), confirm }, channel };
}
