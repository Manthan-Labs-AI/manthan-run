/**
 * Wan 2.2 video recipe constants and pure checks.
 * Flag defaults off. Nothing here downloads weights or starts a runtime.
 */

export const VIDEO_MODEL_ID = "wan2.2-ti2v-5b";

export const VIDEO_HF_REPO = "Anes1032/Wan2.2-TI2V-5B-mlx-q8";

/** Same revision policy as other MLX packs. The laptop pins the snapshot it downloads. */
export const VIDEO_HF_REVISION = "main";

export const VIDEO_MIN_RAM_GB = 36;

/** mlx-video CLI, installed only into ~/.infer-pool/mlx-video-venv. */
export const VIDEO_MLX_PIP =
  "git+https://github.com/Blaizzy/mlx-video.git@87db56a51758fefb748a359b90a5283bb8ba4837";

/** Matches the text MLX pin, but only inside the video venv. */
export const VIDEO_MLX_PACKAGE = "mlx==0.32.3";
export const VIDEO_HUB_PACKAGE = "huggingface_hub==2.2.0";

export const VIDEO_SIZES = [
  { width: 832, height: 480 },
  { width: 480, height: 832 },
] as const;

export const VIDEO_FRAMES = [49, 73] as const;

export const VIDEO_FPS = 24;

export const VIDEO_DEFAULTS = {
  width: 832,
  height: 480,
  frames: 49,
  steps: 25,
  guidance: 5,
  shift: 3,
  scheduler: "unipc" as const,
};

export const VIDEO_SCHEDULERS = ["unipc", "euler", "dpm++"] as const;

export type VideoScheduler = (typeof VIDEO_SCHEDULERS)[number];

export type VideoParams = {
  prompt: string;
  negativePrompt?: string;
  width: number;
  height: number;
  frames: number;
  steps: number;
  guidance: number;
  seed?: number;
  shift: number;
  scheduler: VideoScheduler;
};

export function videoEnabled(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  return /^(1|true|yes|on)$/i.test((env.MANTHAN_VIDEO || "").trim());
}

export function videoMock(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  return /^(1|true|yes|on)$/i.test((env.MANTHAN_VIDEO_MOCK || "").trim());
}

export function isVideoModel(modelId: string | null | undefined): boolean {
  return String(modelId || "").trim().toLowerCase() === VIDEO_MODEL_ID;
}

export function validateVideoParams(input: {
  prompt?: unknown;
  negativePrompt?: unknown;
  width?: unknown;
  height?: unknown;
  frames?: unknown;
  steps?: unknown;
  guidance?: unknown;
  seed?: unknown;
  shift?: unknown;
  scheduler?: unknown;
}): { ok: true; params: VideoParams } | { ok: false; error: string } {
  const prompt = String(input.prompt || "").trim();
  if (!prompt) return { ok: false, error: "prompt is required" };
  if (prompt.length > 4000) return { ok: false, error: "prompt is too long" };

  const width = input.width == null ? VIDEO_DEFAULTS.width : Number(input.width);
  const height = input.height == null ? VIDEO_DEFAULTS.height : Number(input.height);
  const sizeOk = VIDEO_SIZES.some((s) => s.width === width && s.height === height);
  if (!sizeOk) {
    return { ok: false, error: "size must be 832x480 or 480x832" };
  }

  const frames = input.frames == null ? VIDEO_DEFAULTS.frames : Number(input.frames);
  if (!VIDEO_FRAMES.includes(frames as 49 | 73)) {
    return { ok: false, error: "frames must be 49 or 73" };
  }

  const steps = input.steps == null ? VIDEO_DEFAULTS.steps : Number(input.steps);
  if (!Number.isInteger(steps) || steps < 10 || steps > 40) {
    return { ok: false, error: "steps must be an integer from 10 to 40" };
  }

  const guidance =
    input.guidance == null ? VIDEO_DEFAULTS.guidance : Number(input.guidance);
  if (!Number.isFinite(guidance) || guidance < 1 || guidance > 10) {
    return { ok: false, error: "guidance must be from 1 to 10" };
  }

  let seed: number | undefined;
  if (input.seed != null && input.seed !== "") {
    seed = Number(input.seed);
    if (!Number.isInteger(seed) || seed < 0 || seed > 2_147_483_647) {
      return { ok: false, error: "seed must be a non-negative integer" };
    }
  }

  const shift = input.shift == null ? VIDEO_DEFAULTS.shift : Number(input.shift);
  if (!Number.isFinite(shift) || shift < 0 || shift > 20) {
    return { ok: false, error: "shift must be from 0 to 20" };
  }

  const scheduler = String(input.scheduler || VIDEO_DEFAULTS.scheduler);
  if (!VIDEO_SCHEDULERS.includes(scheduler as VideoScheduler)) {
    return { ok: false, error: "scheduler must be unipc, euler, or dpm++" };
  }

  let negativePrompt: string | undefined;
  if (input.negativePrompt != null && String(input.negativePrompt).trim()) {
    negativePrompt = String(input.negativePrompt).trim();
    if (negativePrompt.length > 2000) {
      return { ok: false, error: "negative prompt is too long" };
    }
  }

  return {
    ok: true,
    params: {
      prompt,
      negativePrompt,
      width,
      height,
      frames,
      steps,
      guidance,
      seed,
      shift,
      scheduler: scheduler as VideoScheduler,
    },
  };
}

/** Flags confirmed on mlx_video.models.wan_2.generate. No fps flag: the checkpoint is 24. */
export function videoGenerateArgv(opts: {
  python: string;
  modelDir: string;
  params: VideoParams;
  imagePath?: string;
  outputPath: string;
}): string[] {
  const args = [
    opts.python,
    "-m",
    "mlx_video.models.wan_2.generate",
    "--model-dir",
    opts.modelDir,
    "--prompt",
    opts.params.prompt,
    "--width",
    String(opts.params.width),
    "--height",
    String(opts.params.height),
    "--num-frames",
    String(opts.params.frames),
    "--steps",
    String(opts.params.steps),
    "--guide-scale",
    String(opts.params.guidance),
    "--shift",
    String(opts.params.shift),
    "--scheduler",
    opts.params.scheduler,
    "--output-path",
    opts.outputPath,
  ];
  if (opts.imagePath) args.push("--image", opts.imagePath);
  if (opts.params.negativePrompt) {
    args.push("--negative-prompt", opts.params.negativePrompt);
  }
  if (opts.params.seed != null) args.push("--seed", String(opts.params.seed));
  return args;
}

export function parseDiffusionProgress(
  line: string,
): { step: number; steps: number } | null {
  if (!/Diffusion/i.test(line)) return null;
  const match = line.match(/(\d+)\s*\/\s*(\d+)/);
  if (!match) return null;
  const step = Number(match[1]);
  const steps = Number(match[2]);
  if (!Number.isInteger(step) || !Number.isInteger(steps) || steps < 1) return null;
  return { step, steps };
}

export function isVideoOomText(text: string): boolean {
  return /out of memory|insufficient memory|kIOGPUCommandBufferCallbackError|MTLCommandBuffer|EXC_RESOURCE/i.test(
    text,
  );
}

const PNG = [0x89, 0x50, 0x4e, 0x47];
const JPEG = [0xff, 0xd8, 0xff];
const WEBP_RIFF = [0x52, 0x49, 0x46, 0x46];

export function sniffImage(
  bytes: Uint8Array,
): "png" | "jpeg" | "webp" | null {
  if (bytes.length >= 8 && PNG.every((b, i) => bytes[i] === b)) return "png";
  if (bytes.length >= 3 && JPEG.every((b, i) => bytes[i] === b)) return "jpeg";
  if (
    bytes.length >= 12 &&
    WEBP_RIFF.every((b, i) => bytes[i] === b) &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return "webp";
  }
  return null;
}
