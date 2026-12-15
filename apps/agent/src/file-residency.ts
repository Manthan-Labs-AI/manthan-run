/**
 * How much of a file is in the page cache right now (macOS), in bytes. Used only by the local memory
 * policy of `serve` (shared/local-serve-memory.ts `localResidentModelCreditGb`): the model file's own
 * cached pages need no new memory when the engine maps it again.
 *
 * Method: map the file read-only (PROT_READ, MAP_SHARED), ask `mincore` which pages are resident,
 * unmap. `mincore` reads the page tables only: it never faults a page in, reads the disk or changes
 * the cache. Darwin only; anywhere else, on any error, or for an empty file: null (no credit).
 *
 * Research history: a Python ctypes version of the same probe crashed (EXC_GUARD in munmap, 14 Dec
 * 2026) because ctypes passed the 64-bit address through a default int argument. Here every address
 * and length is a u64, and the mapping is released in `finally`.
 */
import { closeSync, fstatSync, openSync } from "node:fs";

type Ffi = typeof import("bun:ffi");

function openLibc(ffi: Ffi) {
  const T = ffi.FFIType;
  return ffi.dlopen("/usr/lib/libSystem.B.dylib", {
    mmap: { args: [T.u64, T.u64, T.i32, T.i32, T.i32, T.i64], returns: T.u64 },
    munmap: { args: [T.u64, T.u64], returns: T.i32 },
    mincore: { args: [T.u64, T.u64, T.ptr], returns: T.i32 },
    getpagesize: { args: [], returns: T.i32 },
  });
}

type Libc = { lib: ReturnType<typeof openLibc>; ffi: Ffi };

let libc: Libc | null | undefined;

function loadLibc(): Libc | null {
  if (libc !== undefined) return libc;
  libc = null;
  try {
    // Loaded lazily so no other platform (or a non-Bun runtime) ever touches the FFI.
    const ffi: Ffi = require("bun:ffi");
    libc = { lib: openLibc(ffi), ffi };
  } catch {
    libc = null;
  }
  return libc;
}

const MAP_FAILED = 0xffffffffffffffffn;
const PROT_READ = 0x1;
const MAP_SHARED = 0x1;
const MINCORE_INCORE = 0x1;

/** Resident bytes of one file in the page cache, or null when unknown. Never throws. */
export function fileResidentBytes(path: string, platform: NodeJS.Platform = process.platform): number | null {
  if (platform !== "darwin") return null;
  const c = loadLibc();
  if (!c) return null;
  let fd = -1;
  try {
    fd = openSync(path, "r");
    const size = fstatSync(fd).size;
    if (!(size > 0)) return null;
    const len = BigInt(size);
    const addr = BigInt.asUintN(64, BigInt(c.lib.symbols.mmap(0n, len, PROT_READ, MAP_SHARED, fd, 0n)));
    if (addr === MAP_FAILED || addr === 0n) return null;
    try {
      const page = c.lib.symbols.getpagesize();
      if (!(page > 0)) return null;
      const pages = Math.ceil(size / page);
      const vec = new Uint8Array(pages);
      if (c.lib.symbols.mincore(addr, len, c.ffi.ptr(vec)) !== 0) return null;
      let resident = 0;
      for (let i = 0; i < pages; i++) if (vec[i]! & MINCORE_INCORE) resident++;
      // The last page counts only the bytes of the file it holds.
      const lastResident = (vec[pages - 1]! & MINCORE_INCORE) !== 0;
      return Math.max(0, resident * page - (lastResident ? pages * page - size : 0));
    } finally {
      c.lib.symbols.munmap(addr, len);
    }
  } catch {
    return null;
  } finally {
    if (fd >= 0) {
      try {
        closeSync(fd);
      } catch {
        /* already closed */
      }
    }
  }
}

/** Resident bytes of several files (a split model), or null when any is unknown. */
export function filesResidentBytes(paths: readonly string[], platform: NodeJS.Platform = process.platform): number | null {
  let total = 0;
  for (const p of paths) {
    const b = fileResidentBytes(p, platform);
    if (b == null) return null;
    total += b;
  }
  return total;
}
