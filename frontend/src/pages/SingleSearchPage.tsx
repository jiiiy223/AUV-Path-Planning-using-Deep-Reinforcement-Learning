import { memo } from "react";
import { position, useSingleSearch, type Point, type Run } from "../api/singleSearch";
import { SearchMap } from "../visualization/SearchMap";
import "./singleSearch.css";

const methods: Record<string, [string, string, string]> = {
  LawnMower: ["往复式扫描", "Lawn Mower + A*", "M3 20H21V15H3V10H21V5H3"],
  Greedy: ["单步贪心", "Greedy", "M3 20L10 13L15 16L21 5M14 6L21 5L22 12"],
  RHCP: ["滚动时域规划", "RHCP", "M3 20L9 14L6 5M9 14L14 9L21 12M14 9L17 3M9 14L18 20"],
  GuidedRHCP: ["改进 RHCP", "RHCP + A* 全局引导", "M3 20L9 14L16 17L20 11M9 14L6 5M9 14L16 6M13 6H19M16 3V9"],
};
const endings: Record<string, string> = {
  success: "达到覆盖目标", energy: "能量耗尽", timeout: "到达时间上限",
  safety: "触发安全约束", no_safe_action: "无安全动作", guidance_failed: "全局引导失败",
};
const modes: Record<string, string> = {
  guidance: "A* 全局引导", recovery: "安全恢复", greedy: "单步贪心", rhcp: "滚动规划",
  scan: "往复扫描", transfer: "转移航段", lawnmower: "往复扫描",
};
const degrees = (rad: number) => ((rad * 180 / Math.PI) % 360 + 360) % 360;
function clock(seconds: number) {
  return [seconds / 3600, seconds / 60 % 60, seconds % 60]
    .map(v => String(Math.floor(v)).padStart(2, "0")).join(":");
}

function Glyph({ d }: { d: string }) {
  return <svg width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24" aria-hidden="true"><path d={d}/></svg>;
}

const CoverageChart = memo(function CoverageChart({ history, free }: { history: Point[]; free: number }) {
  const [t, count] = history[history.length - 1];
  const max = Math.max(5, Math.ceil(count / free * 20) * 5);
  const x = (s: number) => 1 + 238 * s / Math.max(1, t);
  const y = (n: number) => 61 - 56 * n * 100 / free / max;
  const line = history.map(([s,n],i) => i ? `H${x(s)}V${y(n)}` : `M1 ${y(n)}`).join("");
  return <div className="ss-curve">
    <div><span>覆盖率变化</span><span className="ss-num">0 – {max}%</span></div>
    <svg viewBox="0 0 242 68" width="100%" preserveAspectRatio="none" aria-label="有效覆盖率随时间变化" role="img">
      <defs><linearGradient id="coverageGradient" x1="0" y1="0" x2="0" y2="1">
        <stop stopColor="#32e7c2" stopOpacity=".32"/><stop offset="1" stopColor="#32e7c2" stopOpacity=".03"/>
      </linearGradient></defs>
      <path d="M1 5H239M1 33H239M1 61H239" stroke="#234259" strokeDasharray="3 4"/>
      <path d={line+` V61 H1 Z`} fill="url(#coverageGradient)"/>
      <path d={line} fill="none" stroke="#46e1bd" strokeWidth="2"/>
      <circle cx={x(t)} cy={y(count)} fill="#61f1cd" r="3"/>
    </svg>
    <div className="ss-num"><span>00:00:00</span><span>{clock(t)}</span></div>
  </div>;
});

function SearchStats({ run, time }: { run: Run; time: number }) {
  const { frame, scene } = run;
  const [, east, north, heading] = position(run, time);
  const decision = time > frame.t_s && run.queue.length ? run.queue[0] : frame;
  const [u, v] = frame.current_mps;
  const repeat = frame.repeat_observations / Math.max(1, frame.valid_observations);
  const coverage = 100 * frame.covered_count / scene.free_count;
  const target = 100 * scene.target_coverage;
  const power = frame.energy_left_Wh / Math.max(1, scene.initial_energy_Wh);
  return <aside className="ss-right">
    <section className="ss-pane ss-info">
      <h3><Glyph d="M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z"/>有效覆盖率</h3>
      <div className="ss-percent"><strong className="ss-num">{coverage.toFixed(2)}<small>%</small></strong>
        <span>目标 {target.toFixed(0)}%</span></div>
      <div className="ss-bar"><b style={{ width: coverage+"%" }}/><i style={{ left: target+"%" }}/></div>
      <dl className="ss-data">
        <div><dt>达标栅格</dt><dd>{frame.covered_count.toLocaleString()} / {scene.free_count.toLocaleString()}</dd></div>
        <div><dt>本次新增</dt><dd className="ss-accent">+{frame.new_ij.length} 格</dd></div>
        <div><dt>重复观测率</dt><dd>{(repeat*100).toFixed(1)}%</dd></div>
      </dl>
      <CoverageChart history={run.history} free={scene.free_count}/>
    </section>
    <section className="ss-pane ss-info">
      <h3><Glyph d="M2 12H7L10 4L14 20L17 12H22"/>航行遥测</h3>
      <dl className="ss-data">
        <div><dt>东向 E</dt><dd>{east.toFixed(1)} m</dd></div>
        <div><dt>北向 N</dt><dd>{north.toFixed(1)} m</dd></div>
        <div><dt title="正东 0°，逆时针为正">艏向</dt><dd>{(Math.round(degrees(heading)*10)%3600/10).toFixed(1)}°</dd></div>
        <div title={`截至 ${clock(frame.t_s)}，每个决策周期更新`}><dt>累计航程</dt><dd>{(frame.ground_track_m/1000).toFixed(3)} km</dd></div>
        <div title={`${clock(frame.t_s)} 艇所在位置的实际海流`}><dt>当地海流</dt><dd>{Math.hypot(u,v).toFixed(3)} m/s <span className="ss-current-dir"
          style={{ transform: `rotate(${-degrees(Math.atan2(v,u))}deg)` }}>➜</span></dd></div>
        <div title={`截至 ${clock(frame.t_s)}，每个决策周期更新`}><dt>剩余电量</dt><dd>{(frame.energy_left_Wh/1000).toFixed(3)} kWh</dd></div>
      </dl>
      <div className="ss-bar ss-energy"><b style={{ width: power*100+"%" }}/></div>
      <div className="ss-detail">
        <span>{decision.mode ? modes[decision.mode] ?? decision.mode : "初始采样"}</span>
        <span>{decision.mode ? `规划 ${(decision.planning_s*1000).toFixed(0)} ms` : "等待规划"}</span>
      </div>
    </section>
  </aside>;
}

export function SingleSearchPage({ active }: { active: boolean }) {
  const search = useSingleSearch(active);
  const { run, playing, planning, error, single, speed, catalog } = search;
  if (!run || error) return <div className="ss-loading">
    <div role="status">{error || "正在载入单艇仿真…"}</div>
    {error && <button className="btn" onClick={() => search.reset()}>重新连接</button>}
  </div>;
  const { scene, frame } = run;
  const finished = !!frame.reason;
  const status = frame.reason ? endings[frame.reason] ?? frame.reason :
    planning ? "规划中" : playing ? "搜索中" : search.time > 0 ? "已暂停" : "就绪";
  return <div lang="zh-CN" className="ss-page">
    <aside className="ss-left">
      <section className="ss-pane ss-info ss-config">
        <h3><Glyph d="M3 6H9M13 6H21M3 12H15M19 12H21M3 18H6M10 18H21M9 4V8M15 10V14M10 16V20"/>任务设置</h3>
        <label htmlFor="search-map-select">搜索地图</label>
        <select id="search-map-select" value={scene.map_id} disabled={playing || single}
          onChange={e => search.reset(e.target.value)}>
          {catalog?.maps.map(map => <option key={map.id} value={map.id}>{map.name}　{map.id}</option>)}
        </select>
        <div className="ss-label">规划算法</div>
        <div className="ss-methods" role="group" aria-label="规划算法">
          {catalog?.algorithms.map(a => {
            const [name, subtitle, path] = methods[a.id] ?? [a.name, a.id, "M4 20L20 4"];
            return <button key={a.id} aria-pressed={a.id === scene.algorithm} disabled={playing || single}
              onClick={() => { if (a.id !== scene.algorithm) search.reset(undefined, a.id); }}>
              <Glyph d={path}/><span>{name}<small>{subtitle}</small></span><i/>
            </button>;
          })}
        </div>
        <p className="ss-hint">{playing ? "暂停后可切换地图或算法" : "切换地图或算法将重新开始"}</p>
      </section>
      <section className="ss-pane ss-info ss-controls">
        <div className="ss-live"><span role="status" className={finished && frame.reason !== "success" ? "ss-warn" : ""}>
          <i/>{status}</span><span className="ss-num" title="仿真时间">{clock(search.time)}</span></div>
        <div className="ss-transport">
          <button className="ss-play" onClick={search.toggle} disabled={single || finished}>
            <Glyph d={playing ? "M8 5V19M16 5V19" : "M6 4V20L20 12Z"}/>
            {finished ? "已结束" : playing ? "暂停" : search.time > 0 ? "继续" : "开始"}
          </button>
          <button onClick={search.step} disabled={playing || finished || single} title="前进一个决策周期">
            <Glyph d="M4 5V19L15 12ZM19 5V19"/>单步</button>
          <button onClick={() => search.reset()} title="重置本回合" aria-label="重置"><Glyph d="M4 10A8 8 0 1 1 6 17M4 4V10H10"/></button>
        </div>
        <div className="ss-label">播放速度</div>
        <div className="ss-speeds">
          {[1, 10, 50, 200, 0].map(value => <button key={value} aria-pressed={speed === value} onClick={() => search.setSpeed(value)}>
            {value ? value+"×" : "最快"}
          </button>)}
        </div>
        <p className="ss-hint">每 {scene.cycle_s} 秒采样一次 · 时限 {scene.time_limit_s/3600} 小时</p>
      </section>
    </aside>
    <SearchMap run={run} time={search.time}/>
    <SearchStats run={run} time={search.time}/>
    <div className="ss-caption">
      <span><i className="ss-ring"/>探测半径 {scene.range_m} m</span>
      <span><i className="ss-ring ss-dash"/>单次达标半径 {scene.effective_range_m.toFixed(1)} m</span>
      <span>浅绿色为本次新增达标格，遮挡区域不计入本次覆盖</span>
    </div>
  </div>;
}
