import { useEffect, useRef } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigationType } from "react-router-dom";
import { usePreferences } from "../i18n/locale";
import { label, NAVIGATION, PAGES, REPOSITORY } from "./nav";

export function Preferences({ github = true }: { github?: boolean }) {
  const { locale, theme, t, setLocale, setTheme } = usePreferences();
  return (
    <div className="preferences">
      {github && <a href={REPOSITORY} target="_blank" rel="noreferrer">GitHub</a>}
      <button type="button" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
        aria-label={theme === "dark" ? t("Switch to light theme", "切換為淺色主題") : t("Switch to dark theme", "切換為深色主題")}>
        {theme === "dark" ? t("Light", "淺色") : t("Dark", "深色")}
      </button>
      <button type="button" onClick={() => setLocale(locale === "zh" ? "en" : "zh")}
        lang={locale === "zh" ? "en" : "zh-Hant"}
        aria-label={locale === "zh" ? "EN, switch to English" : "繁中，切換為繁體中文"}>
        {locale === "zh" ? "EN" : "繁中"}
      </button>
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

/** The same navigation in a native modal dialog, which handles Escape, inertness and focus return. */
function Drawer() {
  const { t } = usePreferences();
  const dialog = useRef<HTMLDialogElement>(null);
  const close = () => dialog.current?.close();
  return (
    <>
      <button type="button" className="menu-button" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>
        <svg width="18" height="12" aria-hidden="true"><path d="M0 1h18M0 6h18M0 11h18" stroke="currentColor" strokeWidth="1.5" /></svg>
        {t("Menu", "選單")}
      </button>
      <dialog ref={dialog} className="drawer" aria-label={t("Menu", "選單")}
        onClick={(event) => { if (event.target === event.currentTarget) close(); }}>
        <div className="drawer-body">
          <div className="drawer-head">
            <Link to="/" className="brand" onClick={close}>Semantic Diversity Metrics</Link>
            <button type="button" onClick={close}>{t("Close", "關閉")}</button>
          </div>
          <Navigation onNavigate={close} />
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
