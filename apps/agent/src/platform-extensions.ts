/**
 * Public build: no platform extensions, and the MLX runtime.
 *
 * This is the one file a build may replace. A build that adds managed-service integrations
 * supplies its own `platform-extensions.ts`, which registers them on the registry in
 * `./extensions`. The open runtime registers no service integration: every hook in the agent is a
 * no-op, every other optional feature reports that it is not part of this build, and the engine
 * runs on its own. It registers one optional runtime: MLX on Apple Silicon (`./mlx-runtime`),
 * loaded only when a local serve selects it (`serve --backend`, shared/mlx-backend.ts).
 */
import { feature, registerFeature } from "./extensions";

/** Registers the MLX runtime once. Safe to call any number of times. */
export function loadPlatformExtensions(): void {
  if (!feature("mlxRuntime")) registerFeature("mlxRuntime", () => import("./mlx-runtime"));
}
