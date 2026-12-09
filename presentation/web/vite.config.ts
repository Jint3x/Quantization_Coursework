import { defineConfig } from "vite";
import { resolve } from "path";

// Target: Chrome 100+ (the projector laptop may be a year or more behind). No legacy plugin needed.
export default defineConfig({
  build: {
    target: "chrome100",
    rollupOptions: { input: { index: resolve(__dirname, "index.html"), control: resolve(__dirname, "control.html") } },
  },
});
