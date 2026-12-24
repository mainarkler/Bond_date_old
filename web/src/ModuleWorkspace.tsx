import { FormEvent, useEffect, useMemo, useState } from "react";
import { Download, FileUp, LoaderCircle, Play, RotateCcw } from "lucide-react";

type Props = { moduleId: string; name: string; description: string };
type Field = { key: string; label: string; type?: string; placeholder?: string; required?: boolean; defaultValue?: string };

const today = () => {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}`;
};
const date30 = () => {
  const d = new Date(); d.setDate(d.getDate()-30);
  return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}`;
};
const date90 = () => { const d = new Date(); d.setDate(d.getDate()-90); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}`; };
const yesterday = () => { const d = new Date(); d.setDate(d.getDate()-1); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,"0")}-${String(d.getDate()).padStart(2,"0")}`; };
const API = import.meta.env.VITE_API_BASE_URL ?? "";

const fieldSets: Record<string, Field[]> = {
  "repo": [
    {key:"isins",label:"ISIN (каждый с новой строки; можно вместо файла)",type:"textarea",placeholder:"RU000A..."},
    {key:"overnight",label:"Overnight РЕПО",type:"select",defaultValue:"no"},
    {key:"extra_days",label:"Дополнительные дни РЕПО",type:"number",defaultValue:"2"},
    {key:"only_orange",label:"Показывать только бумаги с отсечкой в периоде",type:"select",defaultValue:"no"},
  ],
  "calendar": [{key:"raw_text",label:"ISIN | количество (количество необязательно)",type:"textarea",placeholder:"RU000A... | 100",required:true}],
  "portfolio": [{key:"raw_text",label:"Позиции: ISIN | количество, каждая с новой строки",type:"textarea",placeholder:"RU000A... | 100",required:true}],
  "market-statistics": [
    {key:"identifier",label:"SECID или ISIN",placeholder:"SBER",required:true},
    {key:"market_kind",label:"Тип рынка",type:"select",defaultValue:"shares"},
    {key:"date_from",label:"Дата начала",type:"date",defaultValue:date90(),required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:yesterday(),required:true},
  ],
  "turnover-export": [
    {key:"identifiers",label:"SECID / ISIN (по одному на строку)",type:"textarea",placeholder:"SBER, GAZP",required:true},
    {key:"market_kind",label:"Тип рынка",type:"select",defaultValue:"shares"},
    {key:"date_from",label:"Дата начала",type:"date",defaultValue:date30(),required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:yesterday(),required:true},
    {key:"include_ndm",label:"Показывать SPEQ / NDM",type:"select",defaultValue:"yes"},
    {key:"include_liquidity_stats",label:"Рассчитать ADTV / MDTV",type:"select",defaultValue:"no"},
  ],
  "variation-margin": [
    {key:"trade_name",label:"Название контракта / SECID",placeholder:"Si-3.27 или GOLD-12.26",required:true},
    {key:"quantity",label:"Количество контрактов",type:"number",defaultValue:"1",required:true},
  ],
  "bonds-market-change": [
    {key:"date_from",label:"Дата начала",type:"date",defaultValue:date30(),required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:today(),required:true},
  ],
  "moex-news": [
    {key:"date",label:"Дата публикаций (необязательно)",type:"date"},
    {key:"isin",label:"ISIN (необязательно)",placeholder:"RU000A...",},
    {key:"days",label:"Период для новостей эмитента, дней",type:"number",defaultValue:"7"},
  ],
  "company-analysis": [
    {key:"query",label:"Компания, тикер или ISIN",placeholder:"Например, SBER или Сбербанк",required:true},
    {key:"depth_days",label:"Глубина поиска новостей, дней",type:"number",defaultValue:"30",required:true},
    {key:"summary_variants",label:"Количество вариантов summary",type:"select",defaultValue:"3"},
  ],
  "sell-stress": [
    {key:"market_kind",label:"Тип инструмента",type:"select",defaultValue:"shares"},
    {key:"entries",label:"ISIN / тикеры; необязательно указать Q после вертикальной черты",type:"textarea",placeholder:"RU0009029540 | 10\nSBER | 5"},
    {key:"use_all_stocks",label:"Рассчитать все акции из индексов MOEX",type:"select",defaultValue:"no"},
    {key:"q_max_shares",label:"Максимальный Q для акций (% free-float)",type:"number",defaultValue:"10"},
    {key:"q_max_bonds",label:"Максимальный Q для облигаций (объём)",type:"number",defaultValue:"300000000"},
    {key:"c_value",label:"Коэффициент C (0–1)",type:"number",defaultValue:"1",required:true},
    {key:"date_from",label:"Дата начала истории",type:"date",defaultValue:"2024-01-01",required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:today(),required:true},
    {key:"q_mode",label:"Распределение Q",type:"select",defaultValue:"log"},
    {key:"q_points",label:"Количество точек графика",type:"number",defaultValue:"200",required:true},
  ],
  "moex-turnover": [
    {key:"identifiers",label:"SECID или ISIN (по одному на строку)",type:"textarea",placeholder:"SBER, GAZP",required:true},
    {key:"date_from",label:"Дата начала",type:"date",defaultValue:date30(),required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:today(),required:true},
    {key:"market_kind",label:"Рынок",type:"select",defaultValue:"shares"},
    {key:"group_by_indices",label:"Группировать акции по IMOEX / MOEXBMI / MOEXBC",type:"select",defaultValue:"yes"},
  ],
  "index-analytics": [
    {key:"analysis_mode",label:"Режим анализа",type:"select",defaultValue:"matrix"},
    {key:"index_codes",label:"Коды индексов (через запятую)",defaultValue:"IMOEX, RTSI",required:true},
    {key:"date_from",label:"Дата начала",type:"date",defaultValue:date30(),required:true},
    {key:"date_to",label:"Дата окончания",type:"date",defaultValue:today(),required:true},
    {key:"requested_dates",label:"Точные даты снимков (необязательно)",placeholder:"2026-01-31, 2026-02-28"},
    {key:"isins",label:"ISIN для точечной проверки (режим «История по ISIN»)",type:"textarea",placeholder:"RU000A..., RU000B..."},
    {key:"as_of_date",label:"Дата проверки ISIN",type:"date",defaultValue:today()},
  ],
};

const notReady: Record<string,string> = {
  repo:"Нужно вынести из app.py проверку ISIN, сопоставление SECID, даты оферт/погашения и расчёт параметров РЕПО.",
  calendar:"Нужно перенести загрузку портфеля, расписания купонов/погашений и экспорт календаря.",
  portfolio:"Нужно перенести сбор рыночных данных, валютную переоценку, duration, отчёт и многостраничный Excel.",
  "turnover-export":"Нужно перенести пакетную выгрузку оборотов акций/облигаций, фильтры NDM и Excel/email-отчёты.",
  "market-statistics":"Нужно перенести историю дневного оборота и количества сделок, графики и выгрузки XLSX/CSV.",
};

function downloadPdf(base64: string, filename: string, mime = "application/pdf") {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i=0;i<binary.length;i++) bytes[i] = binary.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([bytes], {type:mime}));
  const link = document.createElement("a");
  link.href = url; link.download = filename; link.click();
  URL.revokeObjectURL(url);
}


function MiniLineChart({data,valueKey,label}:{data:any[];valueKey:string;label:string}) {
  const values = data.map(row=>Number(row[valueKey])).filter(value=>Number.isFinite(value));
  if(values.length<2) return null;
  const min = Math.min(...values), max = Math.max(...values), span = max-min || 1;
  const points = values.map((value,index)=> {
    const x = 28 + index/(values.length-1)*664;
    const y = 194 - (value-min)/span*160;
    return x+","+y;
  }).join(" ");
  return <div className="chart-card"><b>{label}</b><svg viewBox="0 0 720 230" role="img" aria-label={label}><line x1="28" y1="194" x2="692" y2="194" stroke="var(--line)" strokeWidth="1"/><polyline points={points} fill="none" stroke="var(--accent)" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round"/></svg><div className="chart-foot"><span>Мин.: {min.toLocaleString("ru-RU")}</span><span>Макс.: {max.toLocaleString("ru-RU")}</span></div></div>;
}
function parseEmailList(value:string) {
  const values = value.split(/[;,\s]+/).filter(Boolean);
  const unique = [...new Set(values)];
  const pattern = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/;
  return {valid:unique.filter(item=>pattern.test(item)), invalid:unique.filter(item=>!pattern.test(item))};
}

function encodedHeader(value:string) {
  return "=?UTF-8?B?" + btoa(unescape(encodeURIComponent(value))) + "?=";
}

function downloadEmailDraft(to:string[], cc:string[], subject:string, body:string, attachments:{name:string;mime:string;base64:string}[]) {
  const boundary = "----=_BondDate_" + Date.now();
  const lines = [
    "To: " + to.join(", "),
    ...(cc.length ? ["Cc: " + cc.join(", ")] : []),
    "Subject: " + encodedHeader(subject),
    "MIME-Version: 1.0",
    'Content-Type: multipart/mixed; boundary="' + boundary + '"',
    "",
    "--" + boundary,
    'Content-Type: text/plain; charset="UTF-8"',
    "Content-Transfer-Encoding: 8bit",
    "",
    body,
  ];
  for (const attachment of attachments) {
    lines.push(
      "--" + boundary,
      'Content-Type: ' + attachment.mime + '; name="' + attachment.name + '"',
      "Content-Transfer-Encoding: base64",
      'Content-Disposition: attachment; filename="' + attachment.name + '"',
      "",
      (attachment.base64.match(/.{1,76}/g) || []).join("\r\n"),
    );
  }
  lines.push("--" + boundary + "--", "");
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")], {type:"message/rfc822"}));
  const link = document.createElement("a");
  link.href = url; link.download = "bond-date-report.eml"; link.click();
  URL.revokeObjectURL(url);
}

export default function ModuleWorkspace({moduleId,name,description}:Props) {
  const fields = fieldSets[moduleId] ?? [];
  const initial = useMemo(() => Object.fromEntries(fields.map(f=>[f.key,f.defaultValue ?? ""])), [moduleId]);
  const [values,setValues] = useState<Record<string,string>>(initial);
  const [file,setFile] = useState<File|null>(null);
  const [result,setResult] = useState<any>(null);
  const [error,setError] = useState("");
  const [busy,setBusy] = useState(false);
  const [emailOpen,setEmailOpen] = useState(false);
  const [emailService,setEmailService] = useState("Gmail");
  const [emailTo,setEmailTo] = useState("");
  const [emailCc,setEmailCc] = useState("");
  const [emailSubject,setEmailSubject] = useState("");
  const [emailBody,setEmailBody] = useState("");
  const [emailError,setEmailError] = useState("");

  useEffect(()=>{setValues(initial);setFile(null);setResult(null);setError("");},[moduleId,initial]);

  const update = (key:string,value:string) => setValues(old=>({...old,[key]:value}));
  const request = async (url:string, init?:RequestInit) => {
    const response = await fetch(`${API}${url}`,init);
    const payload = await response.json().catch(()=>({detail:"Сервер вернул некорректный ответ."}));
    if(!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
    return payload;
  };

  const submit = async (event:FormEvent) => {
    event.preventDefault(); setBusy(true);setError("");setResult(null);
    try {
      let payload:any;
      if(moduleId==="repo") {
        const options={overnight:values.overnight==="yes",extra_days:Number(values.extra_days),only_orange:values.only_orange==="yes"};
        if(file) { const form=new FormData();form.append("file",file);form.append("overnight",String(options.overnight));form.append("extra_days",String(options.extra_days));form.append("only_orange",String(options.only_orange));payload=await request("/api/v1/repo/upload",{method:"POST",body:form}); }
        else { const isins=values.isins.split(/[\s,;]+/).filter(Boolean);payload=await request("/api/v1/repo/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({isins,...options})}); }
      } else if(moduleId==="calendar") {
        payload=await request("/api/v1/calendar",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({raw_text:values.raw_text})});
      } else if(moduleId==="portfolio") {
        payload=await request("/api/v1/portfolio/report",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({raw_text:values.raw_text})});
      } else if(moduleId==="market-statistics") {
        const qs="?identifier="+encodeURIComponent(values.identifier)+"&market_kind="+values.market_kind+"&date_from="+values.date_from+"&date_to="+values.date_to;
        payload=await request("/api/v1/market-statistics"+qs);
      } else if(moduleId==="turnover-export") {
        const identifiers=values.identifiers.split(/[\s,;]+/).filter(Boolean);
        payload=await request("/api/v1/turnover-export",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({identifiers,market_kind:values.market_kind,date_from:values.date_from,date_to:values.date_to,include_ndm:values.include_ndm==="yes",include_liquidity_stats:values.include_liquidity_stats==="yes"})});
      } else if(moduleId==="variation-margin") {
        payload=await request("/api/v1/vm/report",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({trade_name:values.trade_name,quantity:Number(values.quantity)})});
      } else if(moduleId==="bonds-market-change") {
        payload=await request(`/api/v1/bonds-market-change?date_from=${values.date_from}&date_to=${values.date_to}`);
      } else if(moduleId==="moex-news") {
        if(values.isin.trim()) payload=await request(`/api/v1/news/isin/${encodeURIComponent(values.isin.trim())}?days=${values.days||7}`);
        else payload=await request(`/api/v1/news${values.date?`?date=${values.date}`:""}`);
      } else if(moduleId==="company-analysis") {
        const body=JSON.stringify({query:values.query});
        const keywordBody=JSON.stringify({keyword:values.query,depth_days:Number(values.depth_days),summary_variants:Number(values.summary_variants)});
        const sections: Array<[string, Promise<any>]> = [
          ["Общий анализ", request("/api/v1/company-analysis",{method:"POST",headers:{"Content-Type":"application/json"},body})],
          ["Новостной AI-анализ", request("/api/v1/company-analysis/keyword",{method:"POST",headers:{"Content-Type":"application/json"},body:keywordBody})],
          ["Инвестиционный сигнал", request("/api/v1/company-analysis/signal",{method:"POST",headers:{"Content-Type":"application/json"},body})],
          ["Фундаментальный анализ", request("/api/v1/company-analysis/fundamental",{method:"POST",headers:{"Content-Type":"application/json"},body})],
        ];
        const settled: PromiseSettledResult<any>[] = await Promise.allSettled(sections.map(([,promise])=>promise));
        const sectionResults: any[] = settled.map((item: PromiseSettledResult<any>)=>item.status==="fulfilled"?item.value:null);
        const partial_errors = settled.flatMap((item: PromiseSettledResult<any>,index: number)=>item.status==="rejected"?[{
          section: sections[index][0],
          error: item.reason instanceof Error ? item.reason.message : String(item.reason),
        }]:[]);
        if (partial_errors.length===sections.length) {
          throw new Error("Не удалось выполнить ни один блок анализа: "+partial_errors.map(item=>item.section+": "+item.error).join("; "));
        }
        payload={analysis:sectionResults[0],keyword:sectionResults[1],signal:sectionResults[2],fundamental:sectionResults[3],partial_errors};
      } else if(moduleId==="sell-stress") {
        const entries=values.entries.split(/\r?\n/).map(line=>line.trim()).filter(Boolean).map(line=>{const parts=line.split(/[|;,\t]+/).map(part=>part.trim()).filter(Boolean);return {identifier:parts[0],q_max:parts[1]?Number(parts[1]):Number(values.market_kind==="shares"?values.q_max_shares:values.q_max_bonds)};});
        payload=await request("/api/v1/sell-stress/batch",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({market_kind:values.market_kind,entries,use_all_stocks:values.use_all_stocks==="yes",q_max:Number(values.market_kind==="shares"?values.q_max_shares:values.q_max_bonds),c_value:Number(values.c_value),date_from:values.date_from,date_to:values.date_to,q_mode:values.q_mode,q_points:Number(values.q_points)})});
      } else if(moduleId==="moex-turnover") {
        const identifiers=values.identifiers.split(/[\s,;]+/).filter(Boolean);
        payload=await request("/api/v1/moex-turnover/portfolio",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({identifiers,date_from:values.date_from,date_to:values.date_to,market_kind:values.market_kind,group_by_indices:values.group_by_indices==="yes"})});
      } else if(moduleId==="index-analytics") {
        const index_codes=values.index_codes.split(/[\s,;]+/).filter(Boolean);
        if(values.analysis_mode==="isin-history") {
          const isins=values.isins.split(/[\s,;]+/).filter(Boolean);
          if(!isins.length) throw new Error("Укажите хотя бы один ISIN.");
          payload=await request("/api/v1/index-membership/history",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({isins,as_of_date:values.as_of_date,index_codes})});
        } else {
          const requested_dates=values.requested_dates.split(/[\s,;]+/).filter(Boolean);
          payload=await request("/api/v1/index-analytics/matrix",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({index_codes,date_from:values.date_from,date_to:values.date_to,requested_dates:requested_dates.length?requested_dates:null})});
        }
      } else if(moduleId==="emission-documents") {
        if(!file) throw new Error("Сначала выберите PDF или DOCX.");
        const form=new FormData();form.append("file",file);
        payload=await request("/api/v1/emission-documents/analyze",{method:"POST",body:form});
      } else {
        throw new Error("Для этого раздела API ещё не подключён.");
      }
      setResult(payload);
    } catch(e) {setError(e instanceof Error?e.message:"Неизвестная ошибка.");}
    finally {setBusy(false);}
  };

  const canRun = fields.length>0 || moduleId==="emission-documents";
  const emailAttachments = [
    result?.excel_base64 ? {name:moduleId==="portfolio"?"portfolio_report.xlsx":moduleId==="calendar"?"bond_calendar.xlsx":moduleId==="moex-turnover"?"moex_turnover_dashboard.xlsx":moduleId==="index-analytics"?"index-weights.xlsx":moduleId==="variation-margin"?"vm_report.xlsx":moduleId==="repo"?"bond_data.xlsx":moduleId==="sell-stress"?"sell_stress_deltaP.xlsx":moduleId==="turnover-export"?"turnover_export.xlsx":moduleId==="bonds-market-change"?"bonds_market_change.xlsx":moduleId==="market-statistics"?"market_statistics.xlsx":"bond-date-report.xlsx",mime:"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",base64:result.excel_base64} : null,
    result?.report_pdf_base64 ? {name:moduleId==="variation-margin"?"vm_report.pdf":"analysis-report.pdf",mime:"application/pdf",base64:result.report_pdf_base64} : null,
  ].filter(Boolean) as {name:string;mime:string;base64:string}[];
  const tableItems = Array.isArray(result?.items) ? result.items : null;
  const columns = tableItems?.length ? Object.keys(tableItems[0]) : [];
  const matrixItems = Array.isArray(result?.matrix) ? result.matrix : [];
  const matrixColumns = matrixItems.length ? Object.keys(matrixItems[0]) : [];
  const summaryItems = Array.isArray(result?.summary) ? result.summary : [];
  const openEmailDraft = () => {
    const to = parseEmailList(emailTo);
    const cc = parseEmailList(emailCc);
    const invalid = [...to.invalid,...cc.invalid];
    if (invalid.length || !to.valid.length) { setEmailError(invalid.length ? "Некорректные адреса: " + invalid.join(", ") : "Укажите хотя бы одного получателя."); return; }
    setEmailError("");
    const params = new URLSearchParams();
    if (cc.valid.length) params.set("cc",cc.valid.join(";"));
    params.set("subject",emailSubject); params.set("body",emailBody);
    let url = "mailto:" + to.valid.join(";") + "?" + params.toString();
    if (emailService==="Gmail") { params.set("view","cm"); params.set("fs","1"); params.set("to",to.valid.join(",")); params.set("su",emailSubject); params.delete("subject"); url="https://mail.google.com/mail/?"+params.toString(); }
    else if (emailService==="Outlook Web") { params.set("to",to.valid.join(";")); url="https://outlook.office.com/mail/deeplink/compose?"+params.toString(); }
    else if (emailService==="Yandex Mail") { params.set("to",to.valid.join(";")); url="https://mail.yandex.ru/compose?"+params.toString(); }
    else if (emailService==="Mail.ru") { params.set("To",to.valid.join(";")); params.set("Subject",emailSubject); params.set("Body",emailBody); url="https://e.mail.ru/compose/?"+params.toString(); }
    window.open(url,"_blank","noopener,noreferrer");
  };
  const downloadEml = () => {
    const to = parseEmailList(emailTo); const cc = parseEmailList(emailCc);
    if (!to.valid.length || to.invalid.length || cc.invalid.length) { setEmailError("Проверьте адреса получателей и CC."); return; }
    setEmailError(""); downloadEmailDraft(to.valid,cc.valid,emailSubject,emailBody,emailAttachments);
  };
  const statsItems = Array.isArray(result?.statistics) ? result.statistics : [];
  const totalsItems = Array.isArray(result?.totals_by_security) ? result.totals_by_security : [];
  const portfolioDaily = Array.isArray(result?.portfolio_daily) ? result.portfolio_daily : [];
  const indexSummary = Array.isArray(result?.index_summary) ? result.index_summary : [];

  return <div className="content module-view">
    <div className="eyebrow">WORKSPACE / {moduleId.toUpperCase()}</div>
    <h1>{name}</h1><p className="module-description">{description}</p>
    {moduleId==="moex-news" && result?.items?.length>0 && <div className="news-list">{result.items.map((item:any,i:number)=><article className="news-card" key={i}><a href={item.url||item.link||"#"} target="_blank" rel="noreferrer"><b>{item.title||item.headline||"Новость MOEX"}</b></a><p>{item.published_at||item.date||item.time||""} · {item.source||"MOEX"}</p>{item.summary&&<p>{item.summary}</p>}</article>)}</div>}
    {moduleId==="variation-margin" && result?.daily_chart_base64 && <div className="chart-card"><b>Gold Daily Close (6M) — USD per gram</b><img className="vm-chart" src={"data:image/png;base64,"+result.daily_chart_base64} alt="Gold daily price"/></div>}
    {moduleId==="variation-margin" && result?.intraday_chart_base64 && <div className="chart-card"><b>Gold Intraday — USD per gram</b><img className="vm-chart" src={"data:image/png;base64,"+result.intraday_chart_base64} alt="Gold intraday price"/></div>}
    {moduleId==="variation-margin" && result?.var_table && <><h3>Value at Risk (VaR)</h3><pre className="json-result">{JSON.stringify(result.var_table,null,2)}</pre></>}
    {moduleId==="variation-margin" && result?.xauusd_news?.length>0 && <><h3>Важные новости XAUUSD</h3>{result.xauusd_news.map((item:any,i:number)=><div className="news-card" key={i}><b>{item.title_ru||item.title}</b><p>{item.published_at} · {item.source}</p><a href={item.url} target="_blank" rel="noreferrer">Оригинал новости ↗</a></div>)}</>}
    {moduleId==="variation-margin" && result?.xauusd_news_error && <div className="result-meta">Новости XAUUSD временно недоступны: {result.xauusd_news_error}</div>}
    {moduleId==="market-statistics" && result?.items?.length>1 && <MiniLineChart data={result.items} valueKey="VALUE" label="Дневной оборот, ₽"/>}
    {moduleId==="market-statistics" && result?.items?.length>1 && <MiniLineChart data={result.items} valueKey="NUMTRADES" label="Количество сделок"/>}
    {moduleId==="moex-turnover" && result?.portfolio_daily?.length>1 && <MiniLineChart data={result.portfolio_daily} valueKey="Оборот, ₽" label="Совокупный оборот портфеля, ₽"/>}
    {canRun ? <form className="workspace-form" onSubmit={submit}>
      <div className="form-head"><div><b>Параметры запроса</b><span>Данные загружаются из действующих сервисов проекта.</span></div><span className="api-chip">LIVE API</span></div>
      {moduleId==="repo" && <label className="file-drop"><FileUp size={21}/><b>{file?.name ?? "Загрузить Excel или CSV с ISIN"}</b><span>CSV, XLSX или XLS · до 20 МБ</span><input type="file" accept=".csv,.xlsx,.xls" onChange={e=>setFile(e.target.files?.[0]??null)}/></label>}{moduleId==="emission-documents" ? <label className="file-drop"><FileUp size={21}/><b>{file?.name ?? "Выберите PDF или DOCX"}</b><span>Максимальный размер — 30 МБ</span><input type="file" accept=".pdf,.docx,application/pdf" onChange={e=>setFile(e.target.files?.[0]??null)}/></label> :
      <div className="form-grid">{fields.map(f=><label className={f.key==="isins"?"wide-field":""} key={f.key}><span>{f.label}</span>{((moduleId==="index-analytics" && ((f.key==="isins" || f.key==="as_of_date") ? values.analysis_mode!=="isin-history" : (f.key==="date_from" || f.key==="date_to" || f.key==="requested_dates") ? values.analysis_mode==="isin-history" : false)) || (moduleId==="sell-stress" && ((f.key==="use_all_stocks" && values.market_kind==="bonds") || (f.key==="q_max_shares" && values.market_kind!=="shares") || (f.key==="q_max_bonds" && values.market_kind!=="bonds")))) ? null : f.type==="select" ? <select value={values[f.key]??""} onChange={e=>update(f.key,e.target.value)}>{(f.key==="q_mode"?[["linear","Линейное"],["log","Логарифмическое"]]:f.key==="analysis_mode"?[["matrix","Матрица индексов"],["isin-history","История по ISIN"]]:f.key==="include_ndm"||f.key==="include_liquidity_stats"||f.key==="group_by_indices"||f.key==="use_all_stocks"||f.key==="overnight"||f.key==="only_orange"?[["yes","Да"],["no","Нет"]]:f.key==="summary_variants"?[["3","3"],["4","4"],["5","5"]]:[["shares","Акции"],["bonds","Облигации"]]).map(([v,l])=><option key={v} value={v}>{l}</option>)}</select> : f.type==="textarea" ? <textarea rows={4} value={values[f.key]??""} placeholder={f.placeholder} required={f.required} onChange={e=>update(f.key,e.target.value)}/> : <input type={f.type??"text"} value={values[f.key]??""} placeholder={f.placeholder} required={f.required} onChange={e=>update(f.key,e.target.value)}/>}</label>)}</div>}
      <div className="form-actions"><span>Расчёты выполняются на сервере; исходные сервисы Python сохраняются.</span><button type="submit" disabled={busy}>{busy?<LoaderCircle className="spin" size={15}/>:<Play size={14}/>} {busy?"Выполняется…":"Выполнить"}</button></div>
    </form> : <div className="empty-state"><div className="empty-icon"><RotateCcw size={22}/></div><h2>Перенос расчётного сценария</h2><p>{notReady[moduleId] ?? "Сценарий будет перенесён на новый backend с сохранением исходной логики."}</p><p>Раздел не подменяет реальные данные демонстрационными значениями.</p></div>}
    {error && <div className="error-panel"><b>Не удалось выполнить запрос</b><span>{error}</span></div>}
    {result && <section className="result-panel"><div className="result-head"><div><b>Результат</b><span>Ответ API · {new Date().toLocaleString("ru-RU")}</span></div><button onClick={()=>setResult(null)} type="button">Очистить</button></div>
      {result.report_pdf_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.report_pdf_base64, moduleId==="variation-margin"?"vm_report.pdf":"emission-analysis.pdf","application/pdf")}><Download size={15}/> Скачать PDF-отчёт</button>}{result.excel_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.excel_base64, moduleId==="index-analytics" ? "index-weights.xlsx" : moduleId==="moex-turnover" ? "moex_turnover_dashboard.xlsx" : moduleId==="calendar" ? "bond_calendar.xlsx" : moduleId==="turnover-export" ? "turnover_export.xlsx" : moduleId==="portfolio" ? "portfolio_report.xlsx" : moduleId==="repo" ? "bond_data.xlsx" : moduleId==="variation-margin" ? "vm_report.xlsx" : moduleId==="bonds-market-change" ? "bonds_market_change.xlsx" : moduleId==="market-statistics" ? "market_statistics.xlsx" : moduleId==="sell-stress" ? "sell_stress_deltaP.xlsx" : "bond-date-report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}><Download size={15}/> Скачать Excel</button>}{result.csv_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.csv_base64, moduleId==="portfolio" ? "portfolio_report.csv" : moduleId==="calendar" ? "bond_calendar.csv" : moduleId==="sell-stress" ? "sell-stress.csv" : moduleId==="turnover-export" ? "turnover-export.csv" : moduleId==="moex-turnover" ? "moex_turnover.csv" : moduleId==="repo" ? "bond_data.csv" : moduleId==="variation-margin" ? "vm_report.csv" : moduleId==="bonds-market-change" ? "bonds_market_change.csv" : "market-statistics.csv", "text/csv")}><Download size={15}/> Скачать CSV</button>}
      {result.statistics_csv_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.statistics_csv_base64, "turnover-liquidity-statistics.csv", "text/csv")}><Download size={15}/> Скачать статистику CSV</button>}
      {result.partial_errors?.length>0 && <div className="error-panel"><b>Часть анализа временно недоступна</b><span>{result.partial_errors.map((item:any)=>item.section+": "+item.error).join(" · ")}</span></div>}{summaryItems.length>0 && <><h3>Сводка по ISIN и индексам</h3><pre className="json-result">{JSON.stringify(summaryItems,null,2)}</pre></>}
      {result.failed_indices?.length>0 && <div className="error-panel">Не удалось загрузить индексы: {result.failed_indices.join(", ")}</div>}
      {result.failed_isins?.length>0 && <div className="error-panel">Не удалось разрешить ISIN: {result.failed_isins.join(", ")}</div>}
      {result.all_count!==undefined && <div className="result-meta">Всего ISIN: {result.all_count} · С отсечкой: {result.danger_count} · Граница: {result.threshold_date}</div>}
      {result.reports && <><h3>Сводные таблицы портфеля</h3><pre className="json-result">{JSON.stringify(result.reports,null,2)}</pre></>}
      {result.freefloat && <><h3>Данные free-float</h3><pre className="json-result">{JSON.stringify(result.freefloat,null,2)}</pre></>}
      {result.unresolved?.length>0 && <div className="error-panel">Не удалось разрешить идентификаторы: {result.unresolved.join(", ")}</div>}
      {result.invalid_isins?.length>0 && <div className="error-panel">ISIN с ошибками проверки: {result.invalid_isins.join(", ")}</div>}
      {result.invalid_format?.length>0 && <div className="error-panel">Неверный формат ISIN: {result.invalid_format.join(", ")}</div>}
      {result.invalid_checksum?.length>0 && <div className="error-panel">Неверная контрольная сумма ISIN: {result.invalid_checksum.join(", ")}</div>}
      {result.meta_csv_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.meta_csv_base64,"sell-stress-meta.csv","text/csv")}><Download size={15}/> Скачать Meta CSV</button>}{result.meta_excel_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.meta_excel_base64,"sell-stress-meta.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}><Download size={15}/> Скачать Meta Excel</button>}{result.html_report_base64 && <button className="download-report" type="button" onClick={()=>downloadPdf(result.html_report_base64,"sell-stress-batch-report.html","text/html")}><Download size={15}/> Скачать HTML-отчёт</button>}{result.meta && <pre className="json-result">{JSON.stringify(result.meta,null,2)}</pre>}{tableItems ? <><div className="result-meta">Строк: {result.count ?? tableItems.length}{result.errors?.length? ` · Ошибок: ${result.errors.length}`:""}</div><div className="table-scroll"><table><thead><tr>{columns.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{tableItems.map((row:any,i:number)=><tr key={i}>{columns.map(c=><td key={c}>{row[c]===null||row[c]===undefined?"—":String(row[c])}</td>)}</tr>)}</tbody></table></div>{totalsItems.length>0 && <><h3>Оборот по инструментам</h3><pre className="json-result">{JSON.stringify(totalsItems,null,2)}</pre></>}{portfolioDaily.length>0 && <><h3>Совокупный оборот по дням</h3><pre className="json-result">{JSON.stringify(portfolioDaily,null,2)}</pre></>}{indexSummary.length>0 && <><h3>Сводка по индексам</h3><pre className="json-result">{JSON.stringify(indexSummary,null,2)}</pre></>}{statsItems.length>0 && <><h3>ADTV / MDTV</h3><pre className="json-result">{JSON.stringify(statsItems,null,2)}</pre></>}{matrixItems.length>0 && <><h3>Матрица весов индексов</h3><div className="table-scroll"><table><thead><tr>{matrixColumns.map(col=><th key={col}>{col}</th>)}</tr></thead><tbody>{matrixItems.map((row:any,i:number)=><tr key={i}>{matrixColumns.map(col=><td key={col}>{row[col]===null||row[col]===undefined?"—":String(row[col])}</td>)}</tr>)}</tbody></table></div></>}{Array.isArray(result.summary) && <><h3>Сводка по ISIN</h3><div className="table-scroll"><table><thead><tr>{Object.keys(result.summary[0]??{}).map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{result.summary.map((row:any,i:number)=><tr key={i}>{Object.keys(row).map(c=><td key={c}>{row[c]===null||row[c]===undefined?"—":String(row[c])}</td>)}</tr>)}</tbody></table></div></>}{result.invalid_isins?.length>0 && <div className="error-panel"><b>Некорректные ISIN</b><span>{result.invalid_isins.join(", ")}</span></div>}{result.failed_indices?.length>0 && <div className="error-panel"><b>Часть индексов не удалось проверить</b><span>{result.failed_indices.join(", ")}</span></div>}{result.failed_isins?.length>0 && <div className="error-panel"><b>Не удалось разрешить ISIN</b><span>{result.failed_isins.join(", ")}</span></div>}{result.errors?.length>0 && <div className="error-panel"><b>Частичные ошибки загрузки</b><span>{result.errors.map((e:any)=>typeof e==="string"?e:JSON.stringify(e)).join(" · ")}</span></div>}</> : <pre className="json-result">{JSON.stringify(Object.fromEntries(Object.entries(result).filter(([k])=>k!=="report_pdf_base64")),null,2)}</pre>}
      {emailAttachments.length>0 && <div className="email-compose">
        <button className="download-report" type="button" onClick={()=>{setEmailOpen(!emailOpen);if(!emailSubject)setEmailSubject(name+" на "+today());if(!emailBody)setEmailBody("Коллеги, добрый день!\n\nНаправляю "+name.toLowerCase()+".\nПожалуйста, см. вложенный файл.\n");}}>📧 Подготовить письмо</button>
        {emailOpen && <div className="workspace-form">
          <div className="form-grid">
            <label><span>Почтовый сервис</span><select value={emailService} onChange={e=>setEmailService(e.target.value)}><option>Почтовый клиент по умолчанию</option><option>Gmail</option><option>Outlook Web</option><option>Yandex Mail</option><option>Mail.ru</option></select></label>
            <label><span>Получатели</span><input value={emailTo} onChange={e=>setEmailTo(e.target.value)} placeholder="name@example.com; team@example.com"/></label>
            <label><span>Копия (CC)</span><input value={emailCc} onChange={e=>setEmailCc(e.target.value)} placeholder="copy@example.com"/></label>
            <label><span>Тема</span><input value={emailSubject} onChange={e=>setEmailSubject(e.target.value)}/></label>
            <label className="wide-field"><span>Текст письма</span><textarea rows={5} value={emailBody} onChange={e=>setEmailBody(e.target.value)}/></label>
          </div>
          <div className="form-actions"><span>Письмо будет подготовлено в выбранном почтовом сервисе; автоматическая отправка не выполняется.</span><button type="button" onClick={openEmailDraft}>Открыть черновик</button><button type="button" onClick={downloadEml}>Скачать .eml с вложением</button></div>
          {emailError && <div className="error-panel">{emailError}</div>}
        </div>}
      </div>}
    </section>}
  </div>;
}
