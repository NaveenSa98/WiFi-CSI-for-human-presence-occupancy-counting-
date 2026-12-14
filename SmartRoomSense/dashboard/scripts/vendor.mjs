// Copy the icon font (Phosphor, regular + fill) and the Inter font from node_modules into public/vendor,
// so the dashboard works offline and the Python server never needs node_modules.
import { cpSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const modules = join(root, "node_modules");
const vendor = join(root, "public", "vendor");

rmSync(vendor, { recursive: true, force: true });

for (const style of ["regular", "fill"]) {
  const from = join(modules, "@phosphor-icons", "web", "src", style);
  const to = join(vendor, "phosphor", style);
  mkdirSync(to, { recursive: true });
  cpSync(from, to, { recursive: true, filter: (src) => !src.endsWith("selection.json") });
}

const interTo = join(vendor, "inter");
mkdirSync(interTo, { recursive: true });
for (const weight of [400, 500]) {
  const file = `inter-latin-${weight}-normal.woff2`;
  cpSync(join(modules, "@fontsource", "inter", "files", file), join(interTo, file));
}

console.log("vendored Phosphor (regular, fill) and Inter (400, 500) into public/vendor");
