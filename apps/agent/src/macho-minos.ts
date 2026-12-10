/**
 * Read a Mach-O file's minimum macOS version (`minos`) in-process.
 *
 * Replaces `otool -l`. On a Mac without the Command Line Tools, /usr/bin/otool is the
 * same stub as /usr/bin/git and /usr/bin/python3: running it pops the "install command
 * line developer tools" dialog. `manthan run` checked every llama.cpp binary with it, so a
 * fresh Mac saw that dialog on first run. Parsing the load commands needs no toolchain.
 */
import { closeSync, openSync, readSync } from "node:fs";

const MH_MAGIC_64 = 0xfeedfacf;
const MH_MAGIC = 0xfeedface;
const FAT_MAGIC = 0xcafebabe;
const FAT_MAGIC_64 = 0xcafebabf;
const LC_VERSION_MIN_MACOSX = 0x24;
const LC_BUILD_VERSION = 0x32;
const CPU_TYPE_ARM64 = 0x0100000c;
const CPU_TYPE_X86_64 = 0x01000007;

/** "major.minor" like otool prints after `minos` (patch dropped when zero). */
export function formatMachoVersion(v: number): string {
  const major = v >>> 16;
  const minor = (v >>> 8) & 0xff;
  const patch = v & 0xff;
  return patch ? `${major}.${minor}.${patch}` : `${major}.${minor}`;
}

function readAt(fd: number, offset: number, length: number): Buffer {
  const buf = Buffer.alloc(length);
  const n = readSync(fd, buf, 0, length, offset);
  return n === length ? buf : buf.subarray(0, n);
}

/** minos of one thin Mach-O image starting at `base`, or null. */
function thinMinos(fd: number, base: number): string | null {
  const head = readAt(fd, base, 32);
  if (head.length < 28) return null;
  const magic = head.readUInt32LE(0);
  if (magic !== MH_MAGIC_64 && magic !== MH_MAGIC) return null;
  const ncmds = head.readUInt32LE(16);
  const sizeofcmds = head.readUInt32LE(20);
  const headerSize = magic === MH_MAGIC_64 ? 32 : 28;
  if (sizeofcmds <= 0 || sizeofcmds > 16 * 1024 * 1024) return null;
  const cmds = readAt(fd, base + headerSize, sizeofcmds);
  let off = 0;
  for (let i = 0; i < ncmds && off + 8 <= cmds.length; i++) {
    const cmd = cmds.readUInt32LE(off);
    const size = cmds.readUInt32LE(off + 4);
    if (size < 8) return null;
    if (cmd === LC_BUILD_VERSION && off + 12 <= cmds.length) {
      return formatMachoVersion(cmds.readUInt32LE(off + 12));
    }
    if (cmd === LC_VERSION_MIN_MACOSX && off + 12 <= cmds.length) {
      return formatMachoVersion(cmds.readUInt32LE(off + 8));
    }
    off += size;
  }
  return null;
}

/**
 * Minimum macOS version a Mach-O (thin or universal) was linked for, or null when the file
 * is not Mach-O or carries no version command. Universal files report the slice matching
 * `arch` (default: this process), else the first slice.
 */
export function machoMinos(path: string, arch: string = process.arch): string | null {
  let fd: number;
  try {
    fd = openSync(path, "r");
  } catch {
    return null;
  }
  try {
    const head = readAt(fd, 0, 8);
    if (head.length < 8) return null;
    const be = head.readUInt32BE(0);
    if (be === FAT_MAGIC || be === FAT_MAGIC_64) {
      const count = head.readUInt32BE(4);
      const entry = be === FAT_MAGIC_64 ? 32 : 20;
      const table = readAt(fd, 8, Math.min(count, 32) * entry);
      const want = arch === "x64" ? CPU_TYPE_X86_64 : CPU_TYPE_ARM64;
      let pick: number | null = null;
      let first: number | null = null;
      for (let i = 0; i < Math.min(count, 32); i++) {
        const o = i * entry;
        if (o + entry > table.length) break;
        const cpu = table.readUInt32BE(o);
        const offset =
          be === FAT_MAGIC_64 ? Number(table.readBigUInt64BE(o + 8)) : table.readUInt32BE(o + 8);
        if (first == null) first = offset;
        if (cpu === want) pick = offset;
      }
      const base = pick ?? first;
      return base == null ? null : thinMinos(fd, base);
    }
    return thinMinos(fd, 0);
  } catch {
    return null;
  } finally {
    closeSync(fd);
  }
}
