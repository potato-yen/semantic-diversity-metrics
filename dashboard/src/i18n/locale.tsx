import { createContext, use, useCallback, useEffect, useLayoutEffect, useMemo, useState, type ReactNode } from "react";

export type Locale = "en" | "zh";
export type Theme = "light" | "dark";
/** Picks the text for the current language. Both languages are always required. */
export type Translate = <T extends ReactNode>(en: T, zh: T) => T;

interface Preferences {
  locale: Locale; theme: Theme; t: Translate;
  setLocale: (locale: Locale) => void; setTheme: (theme: Theme) => void;
}
const Context = createContext<Preferences | null>(null);

function store(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* storage can be blocked; the choice lasts for this visit */ }
}
function stored(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => (stored("sdm-locale") === "zh" ? "zh" : "en"));
  const [theme, setThemeState] = useState<Theme>(() => {
    const saved = stored("sdm-theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => { document.documentElement.lang = locale === "zh" ? "zh-Hant" : "en"; }, [locale]);
  // A layout effect runs before any child effect, so drawings that read theme colors never see the old ones.
  useLayoutEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  const setLocale = useCallback((value: Locale) => { store("sdm-locale", value); setLocaleState(value); }, []);
  const setTheme = useCallback((value: Theme) => { store("sdm-theme", value); setThemeState(value); }, []);
  const t = useCallback<Translate>((en, zh) => (locale === "zh" ? zh : en), [locale]);
  const value = useMemo(() => ({ locale, theme, t, setLocale, setTheme }), [locale, theme, t, setLocale, setTheme]);
  return <Context value={value}>{children}</Context>;
}

export function usePreferences(): Preferences {
  const value = use(Context);
  if (!value) throw new Error("PreferencesProvider is missing");
  return value;
}
export const useT = (): Translate => usePreferences().t;
