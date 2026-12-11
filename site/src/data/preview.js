import { MARK, OG_THEME } from "../brand.js";
import { ogReadouts as projectOgReadouts } from "./index.js";

export function ogReadouts({ mark = MARK, ogTheme = OG_THEME } = {}) {
  return projectOgReadouts({ mark, ogTheme });
}
