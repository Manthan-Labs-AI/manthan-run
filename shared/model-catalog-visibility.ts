/**
 * Models a picker should not offer, decided by the model catalog's own facts: the Mac catalog
 * lifecycle and the model's license. No availability policy here.
 */
import { getMacCatalogEntry } from "./mac-catalog";
import { isEvaluationOnlyLicense, isLicenseUnsafe } from "./model-artifacts";
import { FLEET_MODEL_RECIPES } from "./model-recipes";

/**
 * Mac catalog lifecycle (`shared/mac-catalog.ts`): a Mac-only model whose entry is hidden or
 * internal, and a legacy variant id folded into a build (`*-iq3`), are not offered as a pick.
 * Rows that also run on a GPU server keep their GPU server visibility.
 */
export function hiddenByMacCatalog(key: string): boolean {
  const entry = getMacCatalogEntry(key);
  if (!entry) return false;
  if (entry.id !== key) return true;
  if (entry.lifecycle !== "hidden" && entry.lifecycle !== "internal") return false;
  const row = FLEET_MODEL_RECIPES.find((r) => r.id === key);
  return !row || !row.machineClasses.includes("g4");
}

/** The model's license permits evaluation only (`evaluation_only` in `shared/model-artifacts.ts`). */
export function isEvaluationOnlyModelId(id: string): boolean {
  const key = String(id || "").trim().toLowerCase().replace(/^manthan\//, "");
  return !!key && isEvaluationOnlyLicense(key);
}

/** Hidden by the catalog itself: Mac catalog lifecycle, a license-unsafe row, or an evaluation-only license. */
export function isCatalogHiddenModel(id: string): boolean {
  const key = String(id || "").trim().toLowerCase();
  return hiddenByMacCatalog(key) || isLicenseUnsafe(key) || isEvaluationOnlyModelId(key);
}
