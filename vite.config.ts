import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "/physdeck/",
  build: {
    target: "es2022",
    modulePreload: { polyfill: false },
  },
  test: {
    environment: "jsdom",
    include: ["tests/**/*.test.ts"],
  },
});
