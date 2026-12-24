import { Component, lazy, Suspense, type ReactNode } from "react";
import { HashRouter, Link, Route, Routes } from "react-router-dom";
import { TooltipLayer } from "../components/Tooltip";
import { Landing } from "../experiments/Landing";
import { PreferencesProvider, usePreferences } from "../i18n/locale";
import { Layout } from "./Layout";

const Overview = lazy(() => import("../experiments/Overview"));
const LevelStudy = lazy(() => import("../experiments/LevelStudy"));
const Duplication = lazy(() => import("../experiments/Duplication"));
const Robustness = lazy(() => import("../experiments/Robustness"));
const Prediction = lazy(() => import("../experiments/Prediction"));
const Formula = lazy(() => import("../experiments/Formula"));
const Methods = lazy(() => import("../experiments/Methods"));

function Problem({ error }: { error: Error }) {
  const { t } = usePreferences();
  return (
    <div className="page" role="alert">
      <h1>{t("This page could not be shown", "無法顯示這個頁面")}</h1>
      <p className="mono">{error.message}</p>
      <button type="button" onClick={() => location.reload()}>{t("Reload", "重新載入")}</button>
    </div>
  );
}
class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  override state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  override render() { return this.state.error ? <Problem error={this.state.error} /> : this.props.children; }
}

function NotFound() {
  const { t } = usePreferences();
  return <div className="page"><h1>{t("Page not found", "找不到頁面")}</h1><p><Link to="/overview">{t("Go to the overview", "前往總覽")}</Link></p></div>;
}
/** Keyed by path, so an error on one page is not carried to the next. */
const page = (path: string, element: ReactNode) => <Boundary key={path}><Suspense fallback={<div className="page loading" aria-busy="true" />}>{element}</Suspense></Boundary>;

export function App() {
  return (
    <PreferencesProvider>
      <TooltipLayer>
        <HashRouter>
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route element={<Layout />}>
              <Route path="/overview" element={page("/overview", <Overview />)} />
              <Route path="/intent-richness" element={page("/intent-richness", <LevelStudy key="A" experiment="A" />)} />
              <Route path="/domain-breadth" element={page("/domain-breadth", <LevelStudy key="B" experiment="B" />)} />
              <Route path="/duplication" element={page("/duplication", <Duplication />)} />
              <Route path="/robustness" element={page("/robustness", <Robustness />)} />
              <Route path="/prediction" element={page("/prediction", <Prediction />)} />
              <Route path="/formula" element={page("/formula", <Formula />)} />
              <Route path="/methods" element={page("/methods", <Methods />)} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </HashRouter>
      </TooltipLayer>
    </PreferencesProvider>
  );
}
