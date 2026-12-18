/**
 * Manthan Remote M2, Mac side of the relay: one outbound WSS from `manthan remote` to the Manthan API
 * (/remote/host), authenticated by the member API key `manthan connect` saved (the same unified key as
 * /agent/connect and `manthan launch`) plus this installation's identity (the install secret `manthan run`
 * bound to this Mac's fleet row). No second credential.
 *
 * What it does:
 * - Pairing (`manthan remote pair`): a single-use code with a 128-bit secret, shown only on this Mac; the
 *   phone's join is verified with that secret, both screens show the same six digits, the owner confirms here.
 *   Paired device public keys are pinned in <data>/remote/devices.json (0600). Only a pinned device can open
 *   a channel, whatever the relay says.
 * - Channels: per phone connection, an end-to-end encrypted channel (shared/remote-e2e.ts). Decrypted messages
 *   go to the bridge's own handler, so the phone gets exactly the local page's allow-list (policy.ts
 *   checkCall: no shell, no path, no mode, no "always"). The relay forwards ciphertext only.
 *
 * Off unless the owner runs `manthan remote` (and not with --local-only). It connects only when a device is
 * paired or a pairing is open.
 */

import {
  b64,
  exportPrivatePkcs8,
  formatPairingCode,
  generateStaticKey,
  hostChannelRespond,
  hostPairChallenge,
  hostPairDone,
  importStaticKey,
  newPairingSecret,
  PAIRING_TTL_MS,
  unb64,
  type Bytes,
  type ChannelInit,
  type E2eChannel,
  type PairingSecret,
  type PairJoin,
  type StaticKey,
} from "../../shared/remote-e2e";
import { REMOTE_NOT_ENABLED_CODE, REMOTE_NOT_ENABLED_MESSAGE } from "../../shared/remote-protocol";
import { readPrivateJson, writePrivateFile } from "./state";
import { obj, parseJson, str } from "./types";

/** A paired device older than this must pair again (the Mac enforces it, whatever the relay does). */
export const DEVICE_MAX_AGE_MS = 90 * 24 * 60 * 60_000;
const HEARTBEAT_MS = 20_000;

export type PairedDevice = { deviceId: string; devicePub: string; label: string; pairedAt: number };

export function readDevices(path: string): PairedDevice[] {
  const j = readPrivateJson(path);
  const list = Array.isArray(j?.devices) ? j.devices : [];
  const out: PairedDevice[] = [];
  for (const raw of list) {
    const d = obj(raw);
    const deviceId = str(d.deviceId);
    const devicePub = str(d.devicePub);
    const pairedAt = Number(d.pairedAt);
    if (deviceId && devicePub && Number.isFinite(pairedAt)) out.push({ deviceId, devicePub, label: str(d.label) ?? "Phone", pairedAt });
  }
  return out;
}

export function writeDevices(path: string, devices: PairedDevice[]): void {
  writePrivateFile(path, JSON.stringify({ devices }, null, 2) + "\n");
}

/** This Mac's static key (0600 file). Created on first use; the private half never leaves it. */
export async function loadOrCreateHostKey(path: string): Promise<StaticKey> {
  const j = readPrivateJson(path);
  const priv = str(j?.privateKeyPkcs8);
  const pub = str(j?.publicKey);
  if (priv && pub) {
    try {
      return await importStaticKey(unb64(priv), unb64(pub));
    } catch {
      /* unreadable: replace below (every paired device then has to pair again) */
    }
  }
  const k = await generateStaticKey(true);
  writePrivateFile(path, JSON.stringify({ v: 1, publicKey: b64(k.publicRaw), privateKeyPkcs8: b64(await exportPrivatePkcs8(k)), createdAt: new Date().toISOString() }) + "\n");
  // Re-import non-extractable for use.
  return loadOrCreateHostKey(path);
}

/** The bridge's message handler, as a remote client sees it (bridge.ts addClient). */
export type BridgeClientHub = {
  addClient(send: (frame: string) => void): { handle(text: string, ctx?: { reauthRequired?: boolean }): Promise<void>; close(): void };
};

export type PairingStatus =
  | { state: "waiting"; pairingId: string; expiresAt: number }
  | { state: "confirm"; pairingId: string; expiresAt: number; label: string; sas: string }
  | { state: "paired"; pairingId: string; deviceId: string; label: string }
  | { state: "failed"; pairingId: string; reason: string };

export type RelayStatus = { connected: boolean; state: string; lastError: string | null; devices: number; channels: number };

export type RelayHostOptions = {
  /** The saved connection's API origin (the relay is /remote/host on it). */
  origin: string;
  apiKey: string;
  machineId: string;
  install: { installId: string; secret: string };
  hostKeyPath: string;
  devicesPath: string;
  bridge: BridgeClientHub;
  log: (m: Record<string, unknown>) => void;
  /** Tells the owner's terminal about a state change (connected, refused, pairing). */
  notify?: (line: string) => void;
  /** Wait before trying again after Manthan refused this Mac (revoked key or permission). Default 60 s. */
  refusedRetryMs?: number;
};

type Chan = {
  deviceId: string;
  state: "handshake" | "proving" | "open";
  channel: E2eChannel | null;
  client: { handle(text: string, ctx?: { reauthRequired?: boolean }): Promise<void>; close(): void } | null;
  sendChain: Promise<void>;
  recvChain: Promise<void>;
};

type OpenPairing = {
  secret: PairingSecret;
  expiresAt: number;
  status: PairingStatus;
  conn: string | null;
  join: PairJoin | null;
  transcript: Bytes | null;
};

export function relayHostUrl(origin: string): string {
  const u = new URL("/remote/host", origin);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  return u.toString();
}

export class RelayHost {
  private ws: WebSocket | null = null;
  private hostKey: StaticKey | null = null;
  private chans = new Map<string, Chan>();
  private pairing: OpenPairing | null = null;
  private stopped = false;
  private connected = false;
  private state = "idle";
  private lastError: string | null = null;
  /** The "not enabled" notice is shown once until the relay accepts this Mac again (retries are slow and silent). */
  private notEnabledNoticeShown = false;
  private backoffMs = 1000;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeat: ReturnType<typeof setInterval> | null = null;
  private wantConnection = false;

  constructor(private o: RelayHostOptions) {}

  /** The fingerprint a paired phone shows for this Mac (first 8 characters of the public key, base64). */
  keyFingerprint(): string | null {
    return this.hostKey ? b64(this.hostKey.publicRaw).slice(0, 8) : null;
  }

  devices(): PairedDevice[] {
    return readDevices(this.o.devicesPath);
  }

  status(): RelayStatus {
    return { connected: this.connected, state: this.state, lastError: this.lastError, devices: this.devices().length, channels: [...this.chans.values()].filter((c) => c.state === "open").length };
  }

  /** Connects when a device is paired (otherwise the first `manthan remote pair` connects). */
  async start(): Promise<void> {
    this.hostKey = await loadOrCreateHostKey(this.o.hostKeyPath);
    if (this.devices().length) this.ensureConnected();
  }

  private ensureConnected(): void {
    this.wantConnection = true;
    if (this.ws || this.stopped) return;
    this.connect();
  }

  private connect(): void {
    if (this.stopped) return;
    this.state = "connecting";
    const ws = new WebSocket(relayHostUrl(this.o.origin));
    this.ws = ws;
    let refusal: { code: string; error: string } | null = null;
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "hello", token: this.o.apiKey, machineId: this.o.machineId, installId: this.o.install.installId, installSecret: this.o.install.secret }));
    };
    ws.onmessage = (m) => {
      const f = parseJson(String(m.data));
      if (!f) return;
      if (f.type === "error") refusal = { code: str(f.code) ?? "remote_error", error: str(f.error) ?? "" };
      this.onFrame(f);
    };
    ws.onerror = () => {
      /* onclose follows */
    };
    ws.onclose = (e) => {
      const was = this.connected;
      this.ws = null;
      this.connected = false;
      if (this.heartbeat) clearInterval(this.heartbeat);
      this.heartbeat = null;
      for (const [conn] of this.chans) this.dropChan(conn);
      const r = refusal as { code: string; error: string } | null;
      // Remote not enabled for the workspace (private demonstration, no org.remote.control): say so plainly, once,
      // and keep retrying slowly so a grant made later is picked up without a restart.
      const notEnabled = !!r && (r.code === REMOTE_NOT_ENABLED_CODE || r.error.startsWith(REMOTE_NOT_ENABLED_MESSAGE.slice(0, -1)));
      if (this.pairing && this.pairing.status.state !== "paired") this.failPairing(notEnabled ? REMOTE_NOT_ENABLED_MESSAGE : "the connection to Manthan dropped");
      this.lastError = r ? `${r.code}: ${r.error}` : `closed (${e.code})`;
      this.o.log({ relay: "closed", code: e.code, refusal: r?.code ?? null });
      if (this.stopped) return;
      // Refused (revoked key or permission, not the owner, wrong installation): tell the owner, retry slowly.
      const refused = notEnabled || (!!r && /forbidden|unauthorized|revoked|mismatch|not_owner/.test(`${r.code} ${r.error}`));
      if (notEnabled) {
        if (!this.notEnabledNoticeShown) this.o.notify?.(`[manthan] ${REMOTE_NOT_ENABLED_MESSAGE} Phone access is off; the link on this Mac still works.`);
        this.notEnabledNoticeShown = true;
      } else if (refused) this.o.notify?.(`[manthan] Manthan refused remote control for this Mac: ${r!.error}`);
      else if (was) this.o.notify?.("[manthan] Phone access: connection to Manthan lost, reconnecting.");
      this.state = refused ? "refused" : "reconnecting";
      const delay = refused ? (this.o.refusedRetryMs ?? 60_000) : this.backoffMs;
      this.backoffMs = Math.min(this.backoffMs * 2, 30_000);
      if (this.wantConnection) this.reconnectTimer = setTimeout(() => this.connect(), delay);
    };
  }

  private send(f: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(f));
  }

  private onFrame(f: Record<string, unknown>): void {
    switch (f.type) {
      case "ok":
        this.connected = true;
        this.state = "connected";
        this.backoffMs = 1000;
        this.lastError = null;
        this.notEnabledNoticeShown = false;
        this.o.log({ relay: "connected" });
        this.o.notify?.(`[manthan] Phone access: on. Paired phones can reach this Mac (end-to-end encrypted, key ${this.keyFingerprint() ?? "?"}; the phone shows the same).`);
        this.heartbeat = setInterval(() => this.send({ type: "heartbeat" }), HEARTBEAT_MS);
        this.heartbeat.unref?.();
        if (this.pairing && this.pairing.status.state === "waiting") this.send({ type: "pair_open", pairingId: this.pairing.secret.pairingId });
        return;
      case "pair_opened":
        this.o.log({ pairing: "opened" });
        return;
      case "pair_join":
        void this.onPairJoin(str(f.conn) ?? "", str(f.pairingId) ?? "", str(f.data) ?? "");
        return;
      case "device_open":
        this.onDeviceOpen(str(f.conn) ?? "", str(f.deviceId) ?? "");
        return;
      case "from_device":
        // reauth: Manthan's word that the phone's sign-in is older than the re-authentication limit (bridge.ts
        // refuses starts, prompts and approvals then). Metadata from the relay, like the conn id; never the data.
        this.onDeviceData(str(f.conn) ?? "", str(f.data) ?? "", f.reauth === true);
        return;
      case "device_closed": {
        const conn = str(f.conn) ?? "";
        // A phone that leaves mid-pairing (cancelled on the phone) is never pinned, even if the owner then types y.
        if (this.pairing?.conn === conn && this.pairing.status.state === "confirm") this.failPairing("the phone left before the pairing finished");
        this.dropChan(conn);
        return;
      }
    }
  }

  // ------------------------------------------------------------------------------------------------ pairing

  /** `manthan remote pair`: opens a pairing (replacing an earlier one) and returns the code to show. */
  openPairing(): { code: string; pairingId: string; expiresAt: number } {
    const secret = newPairingSecret();
    const expiresAt = Date.now() + PAIRING_TTL_MS;
    if (this.pairing && this.pairing.status.state !== "paired") this.send({ type: "pair_close", pairingId: this.pairing.secret.pairingId });
    this.pairing = { secret, expiresAt, status: { state: "waiting", pairingId: secret.pairingId, expiresAt }, conn: null, join: null, transcript: null };
    this.ensureConnected();
    if (this.connected) this.send({ type: "pair_open", pairingId: secret.pairingId });
    this.o.log({ pairing: "started" });
    return { code: formatPairingCode(secret), pairingId: secret.pairingId, expiresAt };
  }

  pairingStatus(pairingId: string): PairingStatus | null {
    const p = this.pairing;
    if (!p || p.secret.pairingId !== pairingId) return null;
    if ((p.status.state === "waiting" || p.status.state === "confirm") && Date.now() > p.expiresAt) this.failPairing("the code expired");
    return p.status;
  }

  private failPairing(reason: string): void {
    const p = this.pairing;
    if (!p) return;
    if (p.conn) {
      this.send({ type: "to_device", conn: p.conn, data: JSON.stringify({ step: "refused", reason }) });
      this.send({ type: "close_device", conn: p.conn, reason: "pairing ended" });
    }
    this.send({ type: "pair_close", pairingId: p.secret.pairingId });
    p.status = { state: "failed", pairingId: p.secret.pairingId, reason };
    p.secret.secret.fill(0);
    this.o.log({ pairing: "failed" });
  }

  private async onPairJoin(conn: string, pairingId: string, data: string): Promise<void> {
    const p = this.pairing;
    if (!p || p.secret.pairingId !== pairingId || p.status.state !== "waiting" || Date.now() > p.expiresAt) {
      this.send({ type: "close_device", conn, reason: "no pairing open" });
      return;
    }
    const join = parseJson(data) as PairJoin | null;
    const r = join && this.hostKey ? await hostPairChallenge(p.secret, { machineId: this.o.machineId, publicRaw: this.hostKey.publicRaw }, join) : null;
    if (!r || !join) {
      // Wrong secret or a swapped key: this code is burnt.
      p.conn = conn;
      this.failPairing("the phone's request did not verify");
      return;
    }
    p.conn = conn;
    p.join = join;
    p.transcript = r.transcript;
    p.status = { state: "confirm", pairingId, expiresAt: p.expiresAt, label: join.label, sas: r.sas };
    this.send({ type: "to_device", conn, data: JSON.stringify(r.challenge) });
    this.o.log({ pairing: "confirm" });
  }

  /** The owner answered on this Mac. Only now is the device pinned. */
  async confirmPairing(pairingId: string, accept: boolean): Promise<PairingStatus | null> {
    const p = this.pairing;
    if (!p || p.secret.pairingId !== pairingId || p.status.state !== "confirm" || !p.join || !p.transcript || !p.conn) return this.pairingStatus(pairingId);
    if (!accept) {
      this.failPairing("the owner declined on the Mac");
      return p.status;
    }
    const kept = this.devices().filter((d) => d.deviceId !== p.join!.deviceId);
    kept.push({ deviceId: p.join.deviceId, devicePub: p.join.devicePub, label: p.join.label, pairedAt: Date.now() });
    writeDevices(this.o.devicesPath, kept);
    this.send({ type: "to_device", conn: p.conn, data: JSON.stringify(await hostPairDone(p.secret, p.transcript)) });
    this.send({ type: "pair_close", pairingId });
    p.status = { state: "paired", pairingId, deviceId: p.join.deviceId, label: p.join.label };
    p.secret.secret.fill(0);
    this.o.log({ pairing: "paired", device: p.join.deviceId });
    return p.status;
  }

  /** `manthan remote devices revoke`: unpins the device and ends its open channels. */
  revokeDevice(deviceId: string): boolean {
    const list = this.devices();
    const kept = list.filter((d) => d.deviceId !== deviceId);
    if (kept.length === list.length) return false;
    writeDevices(this.o.devicesPath, kept);
    for (const [conn, c] of this.chans) {
      if (c.deviceId === deviceId) {
        this.send({ type: "close_device", conn, reason: "device revoked on the Mac" });
        this.dropChan(conn);
      }
    }
    this.o.log({ device: "revoked", deviceId });
    return true;
  }

  // ------------------------------------------------------------------------------------------------ channels

  private pinned(deviceId: string): PairedDevice | null {
    const d = this.devices().find((x) => x.deviceId === deviceId);
    if (!d || Date.now() - d.pairedAt > DEVICE_MAX_AGE_MS) return null;
    return d;
  }

  private onDeviceOpen(conn: string, deviceId: string): void {
    if (!conn) return;
    if (!this.pinned(deviceId)) {
      this.o.log({ channel: "refused", reason: "not paired" });
      this.send({ type: "close_device", conn, reason: "this device is not paired with the Mac" });
      return;
    }
    this.chans.set(conn, { deviceId, state: "handshake", channel: null, client: null, sendChain: Promise.resolve(), recvChain: Promise.resolve() });
  }

  private onDeviceData(conn: string, data: string, reauthRequired = false): void {
    const c = this.chans.get(conn);
    if (!c) {
      // Pairing frames have no channel and need none: the phone sends nothing more after joining.
      return;
    }
    c.recvChain = c.recvChain.then(() => this.handleDeviceData(conn, c, data, reauthRequired)).catch((e) => {
      this.o.log({ channel: "closed", reason: e instanceof Error ? e.message.slice(0, 120) : "error" });
      this.send({ type: "close_device", conn, reason: "channel error" });
      this.dropChan(conn);
    });
  }

  private async handleDeviceData(conn: string, c: Chan, data: string, reauthRequired = false): Promise<void> {
    if (c.state === "handshake") {
      const d = this.pinned(c.deviceId);
      if (!d || !this.hostKey) throw new Error("device no longer paired");
      const init = parseJson(data) as ChannelInit | null;
      if (!init) throw new Error("bad handshake");
      const { resp, channel } = await hostChannelRespond(this.hostKey, { machineId: this.o.machineId, deviceId: c.deviceId, devicePub: unb64(d.devicePub) }, init);
      c.channel = channel;
      c.state = "proving";
      this.send({ type: "to_device", conn, data: JSON.stringify(resp) });
      return;
    }
    const msg = await c.channel!.open(data);
    // Every frame, not only the handshake: a device revoked out of band (the 0600 file edited while this runs) or past
    // its 90 days loses its open channel at its next message, which is then not handled (security acceptance 15 Dec 2026).
    if (!this.pinned(c.deviceId)) throw new Error("device no longer paired");
    if (c.state === "proving") {
      // The first frame decrypted: the phone holds the pinned device key.
      if (obj(msg).type !== "hello") throw new Error("expected hello");
      c.state = "open";
      c.client = this.o.bridge.addClient((frame) => this.sealTo(conn, c, frame));
      this.o.log({ channel: "open", device: c.deviceId });
      this.sealTo(conn, c, JSON.stringify({ type: "auth_ok" }));
      return;
    }
    // Frames are decrypted strictly in order (recvChain); requests then run side by side, as on the local page,
    // so a long session/new never holds up a session/cancel.
    const client = c.client!;
    void client.handle(JSON.stringify(msg), { reauthRequired }).catch(() => {});
  }

  private sealTo(conn: string, c: Chan, frame: string): void {
    if (!c.channel) return;
    const ch = c.channel;
    c.sendChain = c.sendChain
      .then(async () => {
        if (this.chans.get(conn) !== c) return;
        const data = await ch.sealBytes(new TextEncoder().encode(frame));
        this.send({ type: "to_device", conn, data });
      })
      .catch(() => {
        this.dropChan(conn);
      });
  }

  private dropChan(conn: string): void {
    const c = this.chans.get(conn);
    if (!c) return;
    this.chans.delete(conn);
    c.client?.close();
  }

  async stop(): Promise<void> {
    this.stopped = true;
    this.wantConnection = false;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    if (this.heartbeat) clearInterval(this.heartbeat);
    if (this.pairing && this.pairing.status.state !== "paired") this.pairing.secret.secret.fill(0);
    for (const [conn] of this.chans) this.dropChan(conn);
    try {
      this.ws?.close(1000, "bridge stopped");
    } catch {
      /* closed */
    }
    this.ws = null;
  }
}

/** For `manthan remote devices`: a readable summary line per paired device (no key material). */
export function describeDevice(d: PairedDevice, now = Date.now()): string {
  const days = Math.floor((now - d.pairedAt) / 86_400_000);
  const left = Math.max(0, Math.floor((DEVICE_MAX_AGE_MS - (now - d.pairedAt)) / 86_400_000));
  return `${d.deviceId}  ${d.label}  paired ${days} day(s) ago, ${left} day(s) left`;
}
