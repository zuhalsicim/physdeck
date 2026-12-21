// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

function physdeckOfflinePwaPlugin(): Plugin {
  return {
    name: "physdeck-offline-pwa",
    apply: "build",
    closeBundle(): void {
      const distDir = path.resolve(import.meta.dirname, "dist");
      if (!fs.existsSync(distDir)) {
        return;
      }
      const assetsDir = path.join(distDir, "assets");
      const hashedAssets = fs.existsSync(assetsDir)
        ? fs
            .readdirSync(assetsDir)
            .sort()
            .map((file) => `./assets/${file}`)
        : [];
      const precacheList = [
        "./",
        "./index.html",
        "./manifest.webmanifest",
        "./icon.svg",
        "./icon-192.png",
        "./icon-512.png",
        "./apple-touch-icon.png",
        ...hashedAssets,
      ];

      const swSource = [
        'const CACHE_NAME = "physdeck-v1.2.0";',
        `const PRECACHE_URLS = ${JSON.stringify(precacheList, null, 2)};`,
        "",
        'self.addEventListener("install", (event) => {',
        "  event.waitUntil(",
        "    caches",
        "      .open(CACHE_NAME)",
        "      .then((cache) => cache.addAll(PRECACHE_URLS))",
        "      .then(() => self.skipWaiting()),",
        "  );",
        "});",
        "",
        'self.addEventListener("activate", (event) => {',
        "  event.waitUntil(",
        "    caches",
        "      .keys()",
        "      .then((keys) =>",
        "        Promise.all(",
        '          keys.filter((k) => k.startsWith("physdeck-") && k !== CACHE_NAME).map((k) => caches.delete(k)),',
        "        ),",
        "      )",
        "      .then(() => self.clients.claim()),",
        "  );",
        "});",
        "",
        'self.addEventListener("fetch", (event) => {',
        "  const req = event.request;",
        '  if (req.method !== "GET") {',
        "    return;",
        "  }",
        "  const url = new URL(req.url);",
        "  if (url.origin !== self.location.origin) {",
        "    return;",
        "  }",
        '  if (req.mode === "navigate") {',
        "    event.respondWith(",
        "      fetch(req)",
        "        .then((res) => {",
        "          if (res.ok) {",
        "            const copy = res.clone();",
        '            void caches.open(CACHE_NAME).then((cache) => cache.put("./index.html", copy));',
        "          }",
        "          return res;",
        "        })",
        "        .catch(() =>",
        '          caches.match("./index.html", { ignoreSearch: true }).then(',
        "            (hit) =>",
        "              hit ||",
        '              caches.match("./", { ignoreSearch: true }) ||',
        '              new Response("Offline", { status: 503, statusText: "Offline" }),',
        "          ),",
        "        ),",
        "    );",
        "    return;",
        "  }",
        "  event.respondWith(",
        "    caches.match(req, { ignoreSearch: true }).then((cached) => {",
        "      const network = fetch(req)",
        "        .then((res) => {",
        "          if (res.ok) {",
        "            const copy = res.clone();",
        "            void caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));",
        "          }",
        "          return res;",
        "        })",
        "        .catch(",
        "          () =>",
        "            cached ||",
        '            new Response("Offline", { status: 503, statusText: "Offline" }),',
        "        );",
        "      return cached || network;",
        "    }),",
        "  );",
        "});",
        "",
      ].join("\n");

      fs.writeFileSync(path.join(distDir, "sw.js"), swSource, "utf8");
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [physdeckOfflinePwaPlugin()],
  build: {
    target: "es2022",
    modulePreload: { polyfill: false },
  },
  test: {
    environment: "jsdom",
    include: ["tests/**/*.test.ts"],
  },
});
