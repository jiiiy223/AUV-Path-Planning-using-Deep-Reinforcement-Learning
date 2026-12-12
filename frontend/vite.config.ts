import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the backend (uvicorn on :8000), so the dashboard talks to the real simulation.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  build: { chunkSizeWarningLimit: 2500 },
});
