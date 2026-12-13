import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 开发时 /v1 代理到本地 ocsr-api（SPEC §2.1：前端不直连 Triton/MLflow；对象存储只走预签名 URL）
const apiTarget = process.env.VITE_API_TARGET ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/v1": { target: apiTarget, changeOrigin: true, ws: true },
      "/dev-objects": { target: apiTarget, changeOrigin: true },
    },
  },
  build: {
    chunkSizeWarningLimit: 1500,
    rollupOptions: { output: { manualChunks: { antd: ["antd", "@ant-design/icons"], react: ["react", "react-dom", "react-router-dom"] } } },
  },
});
