import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const api = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  // `npm run dev` serves the UI and forwards API calls to FastAPI.
  server: { proxy: { "/upload": api, "/ask": api } },
});
