/**
 * User-visible text that depends on the build: account onboarding, where updates come from and
 * whom to ask when something fails.
 *
 * The open runtime uses the neutral text below. A build that adds an account service registers
 * its own text from its `platform-extensions.ts` (the one file a build may replace), so that text
 * never ships in the open runtime. A public build always uses the neutral text, whatever is
 * registered.
 */
import type { ManthanErrorCode } from "./manthan-cli-errors";
import { MANTHAN_PUBLIC_REPO_URL } from "./manthan-release-trust";
import { type Distribution, distributionForBuild } from "./release-channels";

/** The parts of `manthan help` that depend on the build. */
export type HelpPieces = {
  configureLine: string;
  connectLines: string;
  firstTime: string;
  noShareLine: string;
  researchLines: string;
  connectedExamples: string;
  configureExample: string;
};

export type ProductText = {
  help: (ctx: { configPath: string; apiHost: string }) => HelpPieces;
  configure: {
    /** First line of interactive `manthan configure`, after the title. */
    intro: string;
    orgLabel: string;
    apiKeyPrompt: string;
    apiKeyRequired: string;
    /** Non-interactive configure without a key. */
    apiKeyFlagRequired: string;
  };
  /** A build that updates only from an account, with no account configured. */
  updateNoAccount: string;
  /** Default actions of these error codes. */
  errorActions: Partial<Record<ManthanErrorCode, string>>;
  update: {
    swapFailed: string;
    moveAsideFailed: string;
    restoreFailed: (previousPath: string) => string;
    verifyFailed: string;
    checksumMismatch: string;
    notSelfUpdatable: string;
    noBuildPublished: string;
    olderBuild: string;
  };
  machineCredential: { missing: string; placeholder: string };
};

export const NEUTRAL_PRODUCT_TEXT: ProductText = {
  help: ({ configPath }) => ({
    configureLine:
      "  manthan configure   Older setup: writes the organisation id, API host and key without checking them\n                      (prefer `manthan connect`)",
    connectLines: "",
    firstTime: `First time: install with install.sh or build from source (see the README), then
\`manthan pull qwen3.5-4b\` and \`manthan serve qwen3.5-4b\`.
Config file (connected mode only): ${configPath}

Connected mode is optional and needs a Manthan workspace. Local mode needs no account.
To use this Mac from other computers or share it with your team: \`manthan connect --code <install code>\`
(create the code in the Manthan console), then \`manthan run\`.`,
    noShareLine: "  --no-share             Connected mode: keep this Mac private to you (default: shared with your organisation)",
    researchLines: "",
    connectedExamples: "  manthan connect --code <install code>\n  manthan run --no-share\n  manthan status --check\n  manthan launch claude\n",
    configureExample: "",
  }),
  configure: {
    intro: "Connected mode only. Use your Manthan account API key.\n",
    orgLabel: "Organisation ID",
    apiKeyPrompt: "Account API key",
    apiKeyRequired: "Account API key is required.",
    apiKeyFlagRequired: "Non-interactive configure needs --api-key (your account API key).",
  },
  updateNoAccount: [
    "[manthan] This Manthan build updates from a Manthan account only.",
    "  No account is configured on this Mac, so nothing was checked or downloaded.",
    "  To get updates: run `manthan configure` with your account API key, then `manthan update`.",
  ].join("\n"),
  // Commands as a user types them once `manthan` is on PATH (install.sh, `manthan install`), not `./manthan`.
  errorActions: {
    RUNTIME_OS_MISMATCH: "Update macOS to version 14 or later, or run `manthan update` to get a runtime for this macOS version.",
    RUNTIME_INSTALL_FAILED: "Check network access and try again.",
    RUNTIME_START_FAILED:
      "Free memory or pick a smaller model (`manthan models`), then try again. For details run the same command with --verbose.",
    RUNTIME_LIBRARY_MISSING:
      "This is not a memory problem. Run `manthan update` to get a fixed runtime. For details run the same command with --verbose.",
    MEMORY_TOO_LOW: "Close other apps or choose a smaller model from `manthan models`.",
    MODEL_UNSUPPORTED: "Run `manthan models` and pick one listed for this machine.",
    AUTH_FAILED: "Run `manthan connect` with a new install code or key from the Manthan console.",
    API_UNREACHABLE: "Check network / VPN, then run `manthan status --check`.",
    CONFIG_MISSING: "Run `manthan connect`, then `manthan run --connected`. For local use: `manthan serve <model>`.",
    CLI_UPDATE_FAILED: `Check network access and try \`manthan update\` again, or download the latest release from ${MANTHAN_PUBLIC_REPO_URL}/releases.`,
    UNKNOWN: "Try again. For details run the same command with --verbose; `manthan doctor` prints a report to attach to an issue.",
  },
  update: {
    swapFailed: "Your current Manthan is unchanged. Try `manthan update` again.",
    moveAsideFailed: "Download the latest release again, or run update from a writable install path.",
    restoreFailed: (previousPath) => `Reinstall from the latest release. The previous binary may still be at ${previousPath}.`,
    verifyFailed: "Your current Manthan is unchanged. The release may need to be signed again.",
    checksumMismatch: "Try again.",
    notSelfUpdatable: "Use a release binary (not a source checkout), or download the latest release.",
    noBuildPublished: "No release is published for this Mac yet. Try again later.",
    olderBuild: "Your current Manthan is unchanged.",
  },
  machineCredential: {
    missing:
      "MACHINE_TOKEN is not set. Connected mode needs a workspace key: run `manthan connect`, then `manthan run`. " +
      "Local mode (`manthan serve`) needs no credential.",
    placeholder: "MACHINE_TOKEN is a placeholder, not a credential. The API refuses it. Run `manthan connect`.",
  },
};

let registered: ProductText | null = null;
let loader: (() => void) | null = null;

/** Called by a build's `platform-extensions.ts`. Registering a second, different text is an error. */
export function registerProductText(text: ProductText): void {
  if (registered && registered !== text) throw new Error("product text is already registered");
  registered = text;
}

/** Set once by the extension ports: loads the build's extensions before the first lookup. */
export function setProductTextLoader(load: () => void): void {
  loader = load;
}

/** Which text a build uses: a public build always the neutral text, any other the registered text if there is one. */
export function resolveProductText(distribution: Distribution, registeredText: ProductText | null): ProductText {
  if (distribution === "public") return NEUTRAL_PRODUCT_TEXT;
  return registeredText ?? NEUTRAL_PRODUCT_TEXT;
}

/** The text for this build. Public builds always get the neutral text. */
export function productText(distribution: Distribution = distributionForBuild()): ProductText {
  if (distribution !== "public" && !registered && loader) loader();
  return resolveProductText(distribution, registered);
}
