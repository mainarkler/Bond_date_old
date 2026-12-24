import { useEffect, useMemo, useState } from "react";
import {
  Activity, ArrowDownRight, ArrowUpRight, BarChart3, Bell, BriefcaseBusiness,
  CalendarDays, ChevronDown, CircleHelp, FileSpreadsheet, FileText, Gauge,
  Landmark, LayoutDashboard, Menu, Newspaper, Search, Settings2, ShieldAlert,
  Sparkles, Wallet, X,
} from "lucide-react";

type ModuleItem = { id: string; name: string; group: string; description: string };
const API = import.meta.env.VITE_API_BASE_URL ?? "";

const icons: Record<string, typeof Activity> = {
  repo: BriefcaseBusiness, "bonds-market-change": BarChart3, calendar: CalendarDays,
  portfolio: Wallet, "variation-margin": Gauge, "sell-stress": ShieldAlert,
  "index-analytics": Activity, "moex-turnover": BarChart3, "turnover-export": FileSpreadsheet,
  "market-statistics": Landmark, "moex-news": Newspaper, "company-analysis": Sparkles,
  "emission-documents": FileText, issuers: Landmark,
};

const fallbackModules: ModuleItem[] = [
  ["repo","РЕПО-претрейд","Инструменты","Проверка ISIN и ключевых дат."],
  ["bonds-market-change","Bonds Market Change","Рынок","Изменение цен, оборот и дюрация облигаций."],
  ["calendar","Календарь выплат","Инструменты","Купоны и погашения портфеля."],
  ["portfolio","Портфель по ISIN","Инструменты","Оценка смешанного портфеля."],
  ["variation-margin","Вариационная маржа","Инструменты","Расчёт VM по фьючерсам FORTS."],
  ["sell-stress","Sell Stress","Риск","Рыночное воздействие продаж."],
  ["index-analytics","Состав индексов","Рынок","Исторические составы и веса."],
  ["moex-turnover","MOEX turnover","Рынок","Обороты сделок MOEX."],
  ["turnover-export","Выгрузка оборотов","Отчёты","Excel-выгрузка исторических оборотов."],
  ["market-statistics","Статистика рынка","Рынок","Объёмы и количество сделок."],
  ["moex-news","Новости MOEX","Аналитика","Новости по дате и ISIN."],
  ["company-analysis","AI-анализ компании","Аналитика","Новости и фундаментальные факторы."],
  ["emission-documents","Эмиссионные документы","Аналитика","OCR и анализ условий выпуска."],
  ["issuers","Эмитенты облигаций","Данные","Аналитика эмитентов."],
].map(([id,name,group,description]) => ({id,name,group,description}));

const navGroups = ["Обзор", "Инструменты", "Рынок", "Риск", "Аналитика", "Отчёты", "Данные"];

export default function App() {
  const [modules, setModules] = useState<ModuleItem[]>(fallbackModules);
  const [active, setActive] = useState("overview");
  const [query, setQuery] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiOnline, setApiOnline] = useState(false);

  useEffect(() => {
    fetch(`${API}/api/v1/health`).then(r => { if (!r.ok) throw new Error(); return r.json(); })
      .then(() => setApiOnline(true)).catch(() => setApiOnline(false));
    fetch(`${API}/api/v1/modules`).then(r => r.ok ? r.json() : Promise.reject())
      .then(data => { if (Array.isArray(data.items)) setModules(data.items); }).catch(() => undefined);
  }, []);

  const filtered = useMemo(() => modules.filter(m => m.name.toLowerCase().includes(query.toLowerCase())), [modules, query]);
  const selected = modules.find(m => m.id === active);
  const grouped = (group: string) => filtered.filter(m => m.group === group);

  const choose = (id: string) => { setActive(id); setMobileOpen(false); };
  const nav = (
    <>
      <button className={`nav-link ${active === "overview" ? "active" : ""}`} onClick={() => choose("overview")}><LayoutDashboard size={17}/>Обзор</button>
      {navGroups.slice(1).map(group => {
        const items = grouped(group);
        return items.length ? <div className="nav-group" key={group}>
          <div className="nav-label">{group}</div>
          {items.map(item => { const Icon = icons[item.id] ?? Activity; return <button key={item.id} className={`nav-link ${active === item.id ? "active" : ""}`} onClick={() => choose(item.id)}><Icon size={16}/><span>{item.name}</span></button>; })}
        </div> : null;
      })}
    </>
  );

  return <div className="app-shell">
    {mobileOpen && <button className="mobile-scrim" onClick={() => setMobileOpen(false)} aria-label="Закрыть меню"/>}
    <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
      <div className="brand"><div className="brand-mark">B</div><div><strong>bond<span>date</span></strong><small>FINANCIAL WORKSPACE</small></div><button className="mobile-close" onClick={() => setMobileOpen(false)}><X size={18}/></button></div>
      <div className="workspace-switch"><div className="workspace-icon"><Landmark size={17}/></div><div><b>Market desk</b><small>Рабочее пространство</small></div><ChevronDown size={15}/></div>
      <div className="nav-search"><Search size={15}/><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Найти раздел…"/><kbd>⌘ K</kbd></div>
      <nav>{nav}</nav>
      <div className="sidebar-bottom"><div className="help-row"><CircleHelp size={16}/>Центр помощи</div><div className="user-card"><div className="avatar">BD</div><div><b>Bond Date</b><small>Financial analyst</small></div><Settings2 size={16}/></div></div>
    </aside>
    <main className="main">
      <header className="topbar"><div className="crumb"><button className="menu-toggle" onClick={() => setMobileOpen(true)}><Menu size={19}/></button><span>Workspace</span><i>/</i><b>{selected?.name ?? "Обзор"}</b></div><div className="top-actions"><div className={`connection ${apiOnline ? "online" : "offline"}`}><span/>{apiOnline ? "API подключён" : "API не подключён"}</div><button className="icon-btn" aria-label="Уведомления"><Bell size={18}/><em/></button><div className="top-avatar">BD</div></div></header>
      {active === "overview" ? <div className="content">
        <div className="welcome-row"><div><div className="eyebrow">MARKET OVERVIEW <span className="live-dot"/> WORKSPACE</div><h1>Добро пожаловать в Bond Date</h1><p>Единое пространство для анализа облигаций, рынка и портфельных рисков.</p></div><div className="date-chip">24 ДЕКАБРЯ 2026</div></div>
        <div className="status-banner"><div className="status-icon"><Activity size={19}/></div><div><b>Новая платформа готовится к подключению данных</b><span>Интерфейс React создан. Следующий этап — перенос API и расчётных сценариев без потери функций.</span></div><span className="status-tag">MIGRATION</span></div>
        <div className="section-heading"><div><h2>Рабочие инструменты</h2><p>Все разделы исходного приложения собраны в единой навигации.</p></div><span className="count-pill">{modules.length} МОДУЛЕЙ</span></div>
        <div className="module-grid">{modules.map((m,i) => { const Icon = icons[m.id] ?? Activity; return <button className="module-card" key={m.id} onClick={() => choose(m.id)}><div className="module-top"><div className="module-icon"><Icon size={19}/></div><span className="module-arrow">↗</span></div><h3>{m.name}</h3><p>{m.description}</p><div className="module-footer"><span>{m.group}</span><span className="open-label">Открыть <ArrowUpRight size={13}/></span></div></button>; })}</div>
        <div className="bottom-grid"><div className="panel"><div className="panel-head"><div><h3>Архитектура платформы</h3><p>Разделение интерфейса и вычислений</p></div><span className="panel-icon"><Gauge size={17}/></span></div><div className="architecture"><div><b>React + TypeScript</b><small>Web interface</small></div><div className="connector">↓</div><div><b>FastAPI</b><small>API · validation · orchestration</small></div><div className="connector">↓</div><div className="arch-row"><div><b>Python services</b><small>MOEX · analytics · OCR</small></div><div><b>PostgreSQL</b><small>Existing data layer</small></div></div></div></div><div className="panel"><div className="panel-head"><div><h3>План миграции</h3><p>Переход без потери текущих сценариев</p></div><span className="panel-icon"><FileText size={17}/></span></div><div className="milestones"><div className="milestone done"><span>✓</span><div><b>Инвентаризация функций</b><small>Разделы и сервисы исходного проекта</small></div></div><div className="milestone current"><span>2</span><div><b>Новый интерфейс</b><small>React shell и структура навигации</small></div></div><div className="milestone"><span>3</span><div><b>Перенос API и логики</b><small>Расчёты, загрузки, отчёты, PostgreSQL</small></div></div><div className="milestone"><span>4</span><div><b>Тестирование и запуск</b><small>Проверка каждого модуля и удаление Streamlit</small></div></div></div></div></div>
      </div> : <div className="content module-view"><div className="eyebrow">WORKSPACE / {selected?.group.toUpperCase()}</div><h1>{selected?.name ?? "Раздел"}</h1><p className="module-description">{selected?.description}</p><div className="empty-state"><div className="empty-icon"><ArrowDownRight size={22}/></div><h2>Подключение расчётного модуля</h2><p>Интерфейс раздела создан в навигации. На этом этапе API и расчётная логика ещё переносятся из исходного приложения. Данные не подменяются демонстрационными значениями.</p><button className="back-button" onClick={() => choose("overview")}>Вернуться к обзору</button></div></div>}
      <footer><span>Bond Date · Financial Workspace</span><span>React · TypeScript · FastAPI</span></footer>
    </main>
  </div>;
}
