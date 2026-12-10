/**
 * Role names for a machine in a sharded cluster, and the model id such a cluster advertises.
 * Names only: the sharding implementation is not part of this module.
 */
export type ShardRole = "full" | "helper" | "leader" | "auto";

/** Model id advertised for sharded clusters (UI / routing). */
export function shardedModelId(baseModelId: string): string {
  const base = baseModelId.replace(/-sharded$/i, "");
  return `${base}-sharded`;
}
