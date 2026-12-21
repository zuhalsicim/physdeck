// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  readonly userChoice?: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export function applyStoredTheme(): void {
  try {
    const stored = window.localStorage.getItem("theme");
    if (stored === "light" || stored === "dark") {
      document.documentElement.dataset.theme = stored;
    }
  } catch {
    // Ignore storage access restrictions in private contexts.
  }
}

export function resolveEffectiveTheme(): "light" | "dark" {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "dark" || explicit === "light") {
    return explicit;
  }
  if (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  ) {
    return "dark";
  }
  return "light";
}

export function bindThemeToggle(themeBtn: HTMLButtonElement): void {
  const syncLabel = (): void => {
    const current = resolveEffectiveTheme();
    themeBtn.textContent = current === "dark" ? "Light theme" : "Dark theme";
    themeBtn.setAttribute("aria-pressed", current === "dark" ? "true" : "false");
  };
  syncLabel();

  themeBtn.addEventListener("click", () => {
    const nextTheme = resolveEffectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = nextTheme;
    try {
      window.localStorage.setItem("theme", nextTheme);
    } catch {
      // Ignore storage access restrictions in private contexts.
    }
    syncLabel();
  });
}

export function bindPwaInstallAndServiceWorker(
  installBtn: HTMLButtonElement,
  showToast: (msg: string) => void,
): () => void {
  let deferredPrompt: BeforeInstallPromptEvent | null = null;

  const onBeforeInstallPrompt = (ev: Event): void => {
    ev.preventDefault();
    deferredPrompt = ev as BeforeInstallPromptEvent;
    installBtn.hidden = false;
  };

  const onAppInstalled = (): void => {
    deferredPrompt = null;
    installBtn.hidden = true;
    showToast("Offline app installed");
  };

  installBtn.addEventListener("click", () => {
    const promptEvent = deferredPrompt;
    if (!promptEvent) {
      return;
    }
    deferredPrompt = null;
    installBtn.hidden = true;
    void promptEvent.prompt();
  });

  window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
  window.addEventListener("appinstalled", onAppInstalled);

  const isJsdomRuntime =
    typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
  if (!isJsdomRuntime && "serviceWorker" in navigator && window.self === window.top) {
    void navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => undefined);
  }

  return () => {
    window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    window.removeEventListener("appinstalled", onAppInstalled);
  };
}
