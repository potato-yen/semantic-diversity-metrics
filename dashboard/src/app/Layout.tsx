import { useEffect, useRef } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigationType } from "react-router-dom";
import { usePreferences } from "../i18n/locale";
import { label, NAVIGATION, PAGES, REPOSITORY } from "./nav";

/** GitHub mark from Primer Octicons (MIT). */
const GITHUB_MARK = "M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z";

export function Preferences() {
  const { locale, theme, t, setLocale, setTheme } = usePreferences();
  return (
    <div className="preferences">
      <button type="button" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
        aria-label={theme === "dark" ? t("Switch to light theme", "切換為淺色主題") : t("Switch to dark theme", "切換為深色主題")}>
        {theme === "dark" ? t("Light", "淺色") : t("Dark", "深色")}
      </button>
      <button type="button" onClick={() => setLocale(locale === "zh" ? "en" : "zh")}
        lang={locale === "zh" ? "en" : "zh-Hant"}
        aria-label={locale === "zh" ? "EN, switch to English" : "zh-TW，切換為繁體中文"}>
        {locale === "zh" ? "EN" : "zh-TW"}
      </button>
      <a href={REPOSITORY} target="_blank" rel="noreferrer" aria-label={t("GitHub repository", "GitHub 專案")}>
        <svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d={GITHUB_MARK} /></svg>
      </a>
    </div>
  );
}

function Navigation({ onNavigate }: { onNavigate?: () => void }) {
  const { t } = usePreferences();
  return (
    <nav aria-label={t("Pages", "頁面")}>
      {NAVIGATION.map((group, i) => (
        <div className="nav-group" key={i}>
          {group.title && <p className="nav-title">{t(...group.title)}</p>}
          <ul>
            {group.items.map((item) => (
              <li key={item.path}>
                <NavLink to={item.path} onClick={onNavigate}>
                  <span>{label(t, item)}</span>
                  {item.note && <small>{t(...item.note)}</small>}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}

const MenuIcon = () => (
  <svg width="18" height="12" aria-hidden="true"><path d="M0 1h18M0 6h18M0 11h18" stroke="currentColor" strokeWidth="1.5" /></svg>
);

/** The same navigation in a native modal dialog, which handles Escape, inertness and focus return. */
function Drawer() {
  const { t } = usePreferences();
  const dialog = useRef<HTMLDialogElement>(null), button = useRef<HTMLButtonElement>(null);
  const following = useRef(false);
  const close = () => dialog.current?.close();
  const open = () => {
    dialog.current?.showModal();
    // Focus the drawer itself. Otherwise the browser picks the first link and draws a focus ring around it.
    dialog.current?.focus({ preventScroll: true });
  };
  const follow = () => { following.current = true; close(); };
  return (
    <>
      <button ref={button} type="button" className="menu-button" aria-haspopup="dialog" onClick={open}>
        <MenuIcon />
        {t("Menu", "選單")}
      </button>
      <dialog ref={dialog} tabIndex={-1} className="drawer" aria-label={t("Menu", "選單")}
        // Browsers return focus to the opener only if it had focus, and Safari does not focus clicked buttons.
        // After following a link the new page takes the focus instead.
        onClose={() => { if (!following.current) button.current?.focus({ preventScroll: true }); following.current = false; }}
        onClick={(event) => { if (event.target === event.currentTarget) close(); }}>
        <div className="drawer-body">
          <div className="drawer-head">
            <Link to="/" className="brand" onClick={follow}>Semantic Diversity Metrics</Link>
            <button type="button" className="menu-close" onClick={close} aria-label={t("Close menu", "關閉選單")}><MenuIcon /></button>
          </div>
          <Navigation onNavigate={follow} />
        </div>
      </dialog>
    </>
  );
}

export function Layout() {
  const { t } = usePreferences();
  const { pathname } = useLocation();
  const main = useRef<HTMLElement>(null);
  const previous = useRef(pathname);
  const type = useNavigationType();
  useEffect(() => {
    const page = PAGES.find((item) => item.path === pathname);
    document.title = page ? `${label(t, page)} · Semantic Diversity Metrics` : "Semantic Diversity Metrics";
  }, [pathname, t]);
  useEffect(() => {
    if (previous.current === pathname) return;
    previous.current = pathname;
    // A new page starts at its top with focus on the content. Back and forward keep the scroll position.
    main.current?.focus({ preventScroll: true });
    if (type !== "POP") window.scrollTo(0, 0);
  }, [pathname, type]);
  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={(event) => { event.preventDefault(); main.current?.focus(); }}>
        {t("Skip to content", "跳至內容")}
      </a>
      <aside className="sidebar">
        <Link to="/" className="brand">Semantic Diversity Metrics</Link>
        <Navigation />
      </aside>
      <header className="topbar"><Drawer /><Preferences /></header>
      <main id="main" ref={main} tabIndex={-1}><Outlet /></main>
    </div>
  );
}
