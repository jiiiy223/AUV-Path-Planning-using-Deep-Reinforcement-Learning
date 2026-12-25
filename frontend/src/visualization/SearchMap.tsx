import { memo, useRef, useState, type PointerEvent } from "react";
import { position, type Point, type Run, type Scene } from "../api/singleSearch";

export const LAYERS = { flow: "海流", obstacles: "障碍物", track: "航迹", sonar: "声呐范围", coverage: "已覆盖" };
type Layer = keyof typeof LAYERS;
const ticks = Array.from({ length: 6 }, (_, i) => i * 200);
const clamp = (n: number, a: number, b: number) => Math.max(a, Math.min(n, b));

// All SVG geometry below uses a 1000-unit square, east right and north up.
const Sea = memo(function Sea({ scene, flow, obstacles }: { scene: Scene; flow: boolean; obstacles: boolean }) {
  const k = 1000 / scene.size_m;
  const cell = scene.cell_m * k;
  return <>
    <defs>
      <linearGradient id="searchWater" x2="0.85" y2="1">
        <stop stopColor="#092339"/><stop offset="0.56" stopColor="#071c30"/><stop offset="1" stopColor="#072739"/>
      </linearGradient>
      <pattern id="searchCells" patternUnits="userSpaceOnUse" width={cell} height={cell}>
        <path d={`M${cell} 0H0V${cell}`} fill="none" stroke="#1d445c" strokeWidth="1.7"/>
      </pattern>
      <pattern id="searchMajor" patternUnits="userSpaceOnUse" width={cell*5} height={cell*5}>
        <path d={`M${cell*5} 0H0V${cell*5}`} fill="none" stroke="#316078" strokeWidth="2.1"/>
      </pattern>
      <pattern id="searchShoal" patternUnits="userSpaceOnUse" width="12" height="12">
        <rect width="12" height="12" fill="#503833"/>
        <path d="M-2 2L2 -2 M0 12L12 0 M10 14L14 10" stroke="#e49c68" strokeWidth="2.2" opacity=".58"/>
      </pattern>
    </defs>
    <rect width="1000" height="1000" fill="url(#searchWater)"/>
    <rect width="1000" height="1000" fill="url(#searchCells)"/>
    <rect width="1000" height="1000" fill="url(#searchMajor)"/>
    {flow && <g fill="none" stroke="#78c9ff" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.6">
      {scene.currents.map(([x,y,u,v], i) => {
        const speed = Math.hypot(u,v);
        const len = Math.min(45, 9 + speed * 130);
        return speed > 0 && <path key={i} opacity={Math.min(.88, .36 + speed * 2.1)}
          transform={`translate(${x*k},${1000-y*k}) rotate(${-Math.atan2(v,u)*180/Math.PI})`}
          d={`M${-len/2} 0h${len} m-8 -6l8 6 -8 6`}/>;
      })}
    </g>}
    {obstacles && scene.rectangles_m.map(([w,s,e,n],i) =>
      <rect key={i} x={w*k} y={1000-n*k} width={(e-w)*k} height={(n-s)*k}
        fill="url(#searchShoal)" stroke="#ffad74" strokeWidth="2.4"/>)}
  </>;
});

const Coverage = memo(function Coverage({ cells, cell }: { cells: Point[]; cell: number }) {
  return <path fill="#19bf99" stroke="#2dd4ad" strokeWidth="0.7" fillOpacity=".59"
    d={cells.map(([i,j]) => `M${i*cell+1} ${1000-(j+1)*cell+1}h${cell-2}v${cell-2}h${2-cell}z`).join("")}/>;
});

const Trail = memo(function Trail({ points, k }: { points: Point[]; k: number }) {
  const path = points.map(([x,y]) => `${(x*k).toFixed(2)},${(1000-y*k).toFixed(2)}`).join(" ");
  return <g fill="none" strokeLinejoin="round" strokeLinecap="round">
    <polyline points={path} stroke="#071628" strokeWidth="6.5" opacity=".85"/>
    <polyline points={path} stroke="#ffdc74" strokeWidth="3.4"/>
    <circle cx={points[0][0]*k} cy={1000-points[0][1]*k} r="6" fill="#ffdc74" stroke="#071628" strokeWidth="2.4"/>
  </g>;
});

type View = { x: number; y: number; zoom: number };
const full: View = { x: 0, y: 0, zoom: 1 };

export function SearchMap({ run, time }: { run: Run; time: number }) {
  const [view, setView] = useState<View>(full);
  const [hover, setHover] = useState<Point>();
  const [layers, setLayers] = useState<Record<Layer, boolean>>({
    flow: true, obstacles: true, track: true, sonar: true, coverage: true,
  });
  const plot = useRef<SVGGElement>(null);
  const drag = useRef<{ point: Point; view: View }>();
  const { scene, frame, trail, covered } = run;
  const [now, east, north, heading] = position(run, time);
  const { x, y, zoom } = view;
  const k = 1000 / scene.size_m;
  const cell = scene.cell_m * k;
  const partial = run.queue[0]?.track.filter(p => p[0] <= now).map(p => [p[1], p[2]]) ?? [];
  const segment = [frame.xy_m, ...partial, [east, north]].map(([u,v]) => `${u*k},${1000-v*k}`).join(" ");

  function locate(event: PointerEvent) {
    const ctm = plot.current?.getScreenCTM();
    if (!ctm) return;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(ctm.inverse());
    if (drag.current) {
      const { point, view: start } = drag.current;
      const limit = 1000 - 1000 / zoom;
      setView({ x: clamp(start.x + (point[0]-p.x)/zoom,0,limit),
        y: clamp(start.y + (point[1]-p.y)/zoom,0,limit), zoom });
    } else if (event.type === "pointerdown" && zoom > 1) {
      event.currentTarget.setPointerCapture(event.pointerId);
      drag.current = { point: [p.x,p.y], view };
    }
    setHover([(x + clamp(p.x,0,1000)/zoom)/k, (1000-y-clamp(p.y,0,1000)/zoom)/k]);
  }

  function magnify(value: number) {
    const limit = 1000 - 1000/value;
    const center = 500/value;
    setView({ zoom: value, x: clamp(east*k-center,0,limit), y: clamp(1000-north*k-center,0,limit) });
    setHover(undefined);
  }

  return <section className="ss-map ss-pane" aria-label="搜索区域地图">
    <div className="ss-map-tools">
      <div className="ss-map-coordinate">{hover
        ? <span className="ss-num">E {hover[0].toFixed(0)} m　N {hover[1].toFixed(0)} m</span>
        : <>{scene.size_m/1000} × {scene.size_m/1000} km <span> / </span> {scene.cell_m} m 栅格</>}
      </div>
      <div className="ss-zoom">
        <button title="缩小" aria-label="缩小" disabled={zoom === 1} onClick={() => magnify(zoom/2)}>−</button>
        <button title="恢复全图" onClick={() => magnify(1)}>{zoom === 1 ? "全图" : zoom+"×"}</button>
        <button title="以艇为中心放大，可拖动地图" aria-label="放大" disabled={zoom === 8} onClick={() => magnify(zoom*2)}>+</button>
        <button title="定位航行器" aria-label="定位航行器" onClick={() => magnify(Math.max(zoom, 2))}>
          <svg width="16" height="16" viewBox="0 0 20 20" stroke="currentColor" fill="none" strokeWidth="1.6">
            <circle cx="10" cy="10" r="6.5"/><path d="M10 0v6m0 8v6M0 10h6m8 0h6"/><circle cx="10" cy="10" r="1"/>
          </svg>
        </button>
      </div>
    </div>
    <div className="ss-chart">
      <svg viewBox="0 0 1100 1084" width="100%" height="100%" role="img"
        aria-label="北朝上，东向右。箭头表示实际海流，斜线为障碍，绿色格子已达标。">
        <defs><clipPath id="searchBounds"><rect width="1000" height="1000"/></clipPath></defs>
        <g transform="translate(63 24)" ref={plot}>
          <g clipPath="url(#searchBounds)">
            <g transform={`scale(${zoom}) translate(${-x} ${-y})`}>
              <Sea scene={scene} flow={layers.flow} obstacles={layers.obstacles}/>
              {layers.coverage && <>
                <Coverage cells={covered} cell={cell}/>
                {frame.new_ij.map(([i,j]) => <rect key={i+"-"+j} x={i*cell+1} y={1000-(j+1)*cell+1}
                  width={cell-2} height={cell-2} fill="#54f5c8" opacity=".82"/>)}
              </>}
              {layers.track && <>
                <Trail points={trail} k={k}/>
                <polyline points={segment} fill="none" stroke="#ffdc74" strokeWidth="3.4" strokeLinejoin="round"/>
              </>}
              <g transform={`translate(${east*k} ${1000-north*k})`}>
                {layers.sonar && <>
                  <circle r={scene.range_m*k} fill="#46ceff" fillOpacity=".13" stroke="#91eaff" strokeWidth="2.4" vectorEffect="non-scaling-stroke"/>
                  <circle r={scene.effective_range_m*k} fill="none" stroke="#e2fdff" strokeWidth="1.2" strokeDasharray="4 3" vectorEffect="non-scaling-stroke"/>
                </>}
                <g transform={`rotate(${-heading*180/Math.PI}) scale(${1/Math.sqrt(zoom)})`}>
                  <path d="M26 0 5 -6v12z" fill="#fff"/>
                  <path d="M-12 -4L-18 -10L-20 -8L-18 0L-20 8L-18 10L-12 4L-3 4L-5 10L1 10L6 5Q23 4 18 -2Q16 -5 6 -5L1 -10L-5 -10L-3 -4Z"
                    fill="#eefaff" stroke="#0a223b" strokeWidth="2.5" strokeLinejoin="round"/>
                  <path d="M-10 -2H9Q13 0 9 2H-10Z" fill="#087e9d"/>
                </g>
              </g>
            </g>
          </g>
          <rect width="1000" height="1000" stroke="#48728a" strokeWidth="1.8" fill="transparent"
            style={{ cursor: zoom > 1 ? "grab" : "crosshair", touchAction: zoom > 1 ? "none" : "auto" }}
            onPointerDown={locate} onPointerMove={locate} onPointerLeave={() => setHover(undefined)}
            onLostPointerCapture={() => { drag.current = undefined; }}/>
          <g fontSize="18" fill="#89acbf" className="ss-num">
            {ticks.map(t => <g key={t}>
              <path stroke="#638297" strokeWidth="2" d={`M${t} 1000v7 M0 ${t}h-7`}/>
              <text textAnchor="middle" x={t} y="1030">{Math.round((x+t/zoom)/k)}</text>
              <text textAnchor="end" x="-13" y={t+6}>{Math.round((1000-y-t/zoom)/k)}</text>
            </g>)}
            <text x="500" y="1055" textAnchor="middle">东向 E (m)</text>
            <g transform="translate(963 49)" fill="#daf0ff" textAnchor="middle">
              <path d="M0 -32L-12 0L0 -7L12 0Z"/><text y="22" fontSize="21" fontWeight="600">N</text>
            </g>
          </g>
        </g>
      </svg>
    </div>
    <div className="ss-layers" aria-label="地图图层">
      {(Object.keys(LAYERS) as Layer[]).map(key =>
        <button key={key} aria-pressed={layers[key]} title={`${layers[key] ? "隐藏" : "显示"}${LAYERS[key]}`}
          onClick={() => setLayers(prev => ({ ...prev, [key]: !prev[key] }))}>
          <i className={"ss-key ss-key-"+key}/>{LAYERS[key]}
        </button>)}
    </div>
  </section>;
}
