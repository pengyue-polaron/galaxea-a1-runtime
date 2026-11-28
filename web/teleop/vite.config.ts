import { fileURLToPath } from "node:url"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

export default defineConfig({
  base: "/workspace/",
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  build: {
    outDir: fileURLToPath(new URL("../../galaxea_a1_runtime/apps/teleop/viser_assets/dist", import.meta.url)),
    // Open tabs may still request lazy chunks from the previous build.
    emptyOutDir: false,
  },
})
