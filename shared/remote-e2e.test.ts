import { describe, expect, test } from "bun:test";
import {
  b64,
  E2eChannel,
  formatPairingCode,
  generateStaticKey,
  hostChannelRespond,
  hostPairChallenge,
  hostPairDone,
  newPairingSecret,
  parsePairingCode,
  phoneChannelStart,
  phoneCheckChallenge,
  phoneCheckDone,
  phonePairJoin,
  randomBytes,
  unb64,
  type ChannelResp,
} from "./remote-e2e";

const MACHINE = "node-test-mac";

async function paired() {
  const host = await generateStaticKey(false);
  const device = await generateStaticKey(false);
  return { host, device, deviceId: "d_testdevice01" };
}

async function channelPair() {
  const { host, device, deviceId } = await paired();
  const start = await phoneChannelStart(device, { machineId: MACHINE, deviceId, hostPub: host.publicRaw });
  const { resp, channel: hostCh } = await hostChannelRespond(host, { machineId: MACHINE, deviceId, devicePub: device.publicRaw }, start.init);
  const phoneCh = await start.finish(resp);
  return { host, device, deviceId, hostCh, phoneCh, init: start.init, resp };
}

describe("pairing code", () => {
  test("round trip, grouped, case and separator tolerant; 128-bit secret", () => {
    const p = newPairingSecret();
    const code = formatPairingCode(p);
    expect(code).toMatch(/^([A-Z0-9]{4}-){8}[A-Z0-9]{4}$/);
    const back = parsePairingCode(code.toLowerCase().replace(/-/g, " "))!;
    expect(back.pairingId).toBe(p.pairingId);
    expect(b64(back.secret)).toBe(b64(p.secret));
    expect(p.secret.length).toBe(16);
    expect(parsePairingCode(code.slice(0, -4))).toBeNull();
    expect(parsePairingCode("not a code")).toBeNull();
  });
});

describe("pairing transcript", () => {
  test("happy path: both sides derive the same SAS, done verifies", async () => {
    const p = newPairingSecret();
    const { host, device, deviceId } = await paired();
    const join = await phonePairJoin(p, { deviceId, publicRaw: device.publicRaw, label: "iPhone Safari" });
    const r = (await hostPairChallenge(p, { machineId: MACHINE, publicRaw: host.publicRaw }, join))!;
    expect(r).not.toBeNull();
    const ph = (await phoneCheckChallenge(p, join, r.challenge))!;
    expect(ph.sas).toBe(r.sas);
    expect(ph.sas).toMatch(/^\d{3} \d{3}$/);
    expect(b64(ph.hostPub)).toBe(b64(host.publicRaw));
    expect(await phoneCheckDone(p, ph.transcript, await hostPairDone(p, r.transcript))).toBe(true);
  });

  test("a relay that swaps the device key, or does not know the secret, fails on the Mac", async () => {
    const p = newPairingSecret();
    const { host, device, deviceId } = await paired();
    const evil = await generateStaticKey(false);
    const join = await phonePairJoin(p, { deviceId, publicRaw: device.publicRaw, label: "iPhone" });
    expect(await hostPairChallenge(p, { machineId: MACHINE, publicRaw: host.publicRaw }, { ...join, devicePub: b64(evil.publicRaw) })).toBeNull();
    expect(await hostPairChallenge(p, { machineId: MACHINE, publicRaw: host.publicRaw }, { ...join, label: "Other" })).toBeNull();
    const guess = { ...p, secret: randomBytes(16) };
    const forged = await phonePairJoin(guess, { deviceId, publicRaw: evil.publicRaw, label: "iPhone" });
    expect(await hostPairChallenge(p, { machineId: MACHINE, publicRaw: host.publicRaw }, forged)).toBeNull();
  });

  test("a relay that swaps the Mac's key or machine id fails on the phone", async () => {
    const p = newPairingSecret();
    const { host, device, deviceId } = await paired();
    const evil = await generateStaticKey(false);
    const join = await phonePairJoin(p, { deviceId, publicRaw: device.publicRaw, label: "iPhone" });
    const r = (await hostPairChallenge(p, { machineId: MACHINE, publicRaw: host.publicRaw }, join))!;
    expect(await phoneCheckChallenge(p, join, { ...r.challenge, hostPub: b64(evil.publicRaw) })).toBeNull();
    expect(await phoneCheckChallenge(p, join, { ...r.challenge, machineId: "node-other" })).toBeNull();
    expect(await phoneCheckDone(p, r.transcript, { step: "done", mac: b64(randomBytes(32)) })).toBe(false);
  });
});

describe("channel", () => {
  test("messages both ways, in order; padded to size buckets", async () => {
    const { hostCh, phoneCh } = await channelPair();
    const a = await phoneCh.seal({ id: 1, method: "session/prompt", params: { text: "hello" } });
    expect(await hostCh.open(a)).toEqual({ id: 1, method: "session/prompt", params: { text: "hello" } });
    const b = await hostCh.seal({ type: "event", n: 2 });
    expect(await phoneCh.open(b)).toEqual({ type: "event", n: 2 });
    // short and slightly longer messages give the same ciphertext length (256-byte bucket)
    const s1 = unb64(await phoneCh.seal({ t: "x" })).length;
    const s2 = unb64(await phoneCh.seal({ t: "x".repeat(150) })).length;
    expect(s1).toBe(s2);
    expect(unb64(await phoneCh.seal({ t: "x".repeat(2000) })).length).toBe(4096 + 16);
  });

  test("replay, reorder, tamper and a wrong key are all refused (and end the channel)", async () => {
    const one = await channelPair();
    const f1 = await one.phoneCh.seal({ n: 1 });
    const f2 = await one.phoneCh.seal({ n: 2 });
    expect(await one.hostCh.open(f1)).toEqual({ n: 1 });
    await expect(one.hostCh.open(f1)).rejects.toThrow(/decrypt/); // replay
    const two = await channelPair();
    const g1 = await two.phoneCh.seal({ n: 1 });
    const g2 = await two.phoneCh.seal({ n: 2 });
    await expect(two.hostCh.open(g2)).rejects.toThrow(/decrypt/); // reorder
    void g1;
    const three = await channelPair();
    const h1 = unb64(await three.phoneCh.seal({ n: 1 }));
    h1[5] ^= 1;
    await expect(three.hostCh.open(b64(h1))).rejects.toThrow(/decrypt/); // tamper
    const four = await channelPair();
    await expect(four.hostCh.open(f2)).rejects.toThrow(/decrypt/); // another connection's key
  });

  test("a relay that answers with its own key is detected by the phone (Mac authentication)", async () => {
    const { host, device, deviceId } = await paired();
    const relayKey = await generateStaticKey(false);
    const start = await phoneChannelStart(device, { machineId: MACHINE, deviceId, hostPub: host.publicRaw });
    const fake = await hostChannelRespond(relayKey, { machineId: MACHINE, deviceId, devicePub: device.publicRaw }, start.init);
    await expect(start.finish(fake.resp)).rejects.toThrow(/not the paired Mac/);
  });

  test("an unpaired device cannot produce a valid first frame (phone authentication)", async () => {
    const { host, device, deviceId } = await paired();
    const stranger = await generateStaticKey(false);
    // The stranger claims the paired device id but holds another key.
    const start = await phoneChannelStart(stranger, { machineId: MACHINE, deviceId, hostPub: host.publicRaw });
    const { resp, channel } = await hostChannelRespond(host, { machineId: MACHINE, deviceId, devicePub: device.publicRaw }, start.init);
    // The stranger cannot even verify the Mac's confirm, and anything it sends does not open on the Mac.
    await expect(start.finish(resp)).rejects.toThrow();
    const forgedKey = await crypto.subtle.importKey("raw", randomBytes(32), "AES-GCM", false, ["encrypt", "decrypt"]);
    const forged = new E2eChannel(forgedKey, forgedKey, randomBytes(32));
    await expect(channel.open(await forged.seal({ type: "hello" }))).rejects.toThrow(/decrypt/);
  });

  test("a replayed handshake gets fresh keys: old frames do not open", async () => {
    const { host, device, deviceId, init, phoneCh } = await channelPair();
    const old = await phoneCh.seal({ type: "hello" });
    const again = await hostChannelRespond(host, { machineId: MACHINE, deviceId, devicePub: device.publicRaw }, init);
    await expect(again.channel.open(old)).rejects.toThrow(/decrypt/);
    expect((again.resp as ChannelResp).eh).not.toBe("");
  });

  test("the ciphertext does not contain the plaintext", async () => {
    const { phoneCh } = await channelPair();
    const canary = "CANARY-" + b64(randomBytes(12));
    const ct = await phoneCh.seal({ text: canary });
    expect(ct.includes(canary)).toBe(false);
    expect(Buffer.from(unb64(ct)).toString("latin1").includes(canary)).toBe(false);
  });
});
