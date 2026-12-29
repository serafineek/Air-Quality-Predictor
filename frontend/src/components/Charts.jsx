import { useId } from 'react';
import { formatNumber } from '../lib/air';
import '../styles/Charts.css';

// Proste wykresy SVG bez zewnętrznych bibliotek. Kolory biorą się ze zmiennych CSS,
// więc działają w obu motywach.

const W = 560;
const H = 260;
const PAD = { top: 14, right: 16, bottom: 34, left: 44 };

function niceMax(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exp = 10 ** Math.floor(Math.log10(value));
  const n = value / exp;
  const nice = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
  return nice * exp;
}

function ticks(max, count = 4) {
  return Array.from({ length: count + 1 }, (_, i) => (max / count) * i);
}

export function Legend({ items }) {
  return (
    <ul className="chart-legend">
      {items.map((item) => (
        <li key={item.label}>
          <span
            className={`chart-swatch ${item.dashed ? 'is-dashed' : ''}`}
            style={{ background: item.color }}
          />
          {item.label}
        </li>
      ))}
    </ul>
  );
}

// series: [{ label, color, values: [number|null], dashed }], categories: ['sty', ...]
export function LineChart({ categories, series, yLabel, yMax, height = H, ariaLabel }) {
  const max = niceMax(yMax ?? Math.max(...series.flatMap((s) => s.values.filter((v) => v != null)), 1));
  const iw = W - PAD.left - PAD.right;
  const ih = height - PAD.top - PAD.bottom;
  const x = (i) => PAD.left + (categories.length === 1 ? iw / 2 : (i / (categories.length - 1)) * iw);
  const y = (v) => PAD.top + ih - (v / max) * ih;

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={ariaLabel}>
        {ticks(max).map((t) => (
          <g key={t}>
            <line className="chart-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text className="chart-tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">
              {formatNumber(t, 1)}
            </text>
          </g>
        ))}
        {categories.map((c, i) =>
          c ? (
            <text key={`${i}-${c}`} className="chart-tick" x={x(i)} y={height - 12} textAnchor="middle">
              {c}
            </text>
          ) : null
        )}
        {series.map((s) => {
          const segments = [];
          let current = [];
          s.values.forEach((v, i) => {
            if (v == null) {
              if (current.length) segments.push(current);
              current = [];
            } else current.push([x(i), y(v)]);
          });
          if (current.length) segments.push(current);
          return (
            <g key={s.label}>
              {segments.map((seg, idx) => (
                <polyline
                  key={idx}
                  className="chart-line"
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.width ?? 2.2}
                  strokeDasharray={s.dashed ? '5 4' : undefined}
                  points={seg.map((p) => p.join(',')).join(' ')}
                />
              ))}
              {categories.length <= 14 &&
                s.values.map(
                  (v, i) =>
                    v != null && <circle key={i} cx={x(i)} cy={y(v)} r={2.6} fill={s.color} />
                )}
            </g>
          );
        })}
      </svg>
      {yLabel && <figcaption className="chart-caption">{yLabel}</figcaption>}
    </figure>
  );
}

// Słupki pionowe: items [{label, value, color}]
export function ColumnChart({ items, yLabel, yMax, height = 220, ariaLabel, valueFormat }) {
  const max = niceMax(yMax ?? Math.max(...items.map((i) => i.value ?? 0), 1));
  const iw = W - PAD.left - PAD.right;
  const ih = height - PAD.top - PAD.bottom;
  const slot = iw / items.length;
  const bw = Math.min(46, slot * 0.62);
  const y = (v) => PAD.top + ih - (v / max) * ih;

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={ariaLabel}>
        {ticks(max).map((t) => (
          <g key={t}>
            <line className="chart-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text className="chart-tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">
              {formatNumber(t, 1)}
            </text>
          </g>
        ))}
        {items.map((item, i) => {
          const cx = PAD.left + slot * i + slot / 2;
          const v = item.value ?? 0;
          return (
            <g key={`${i}-${item.label}`}>
              <rect
                x={cx - bw / 2}
                y={y(v)}
                width={bw}
                height={Math.max(0, PAD.top + ih - y(v))}
                fill={item.color || 'var(--series-1)'}
              />
              {item.value != null && items.length <= 12 && (
                <text className="chart-value" x={cx} y={y(v) - 5} textAnchor="middle">
                  {valueFormat ? valueFormat(item.value) : formatNumber(item.value, 1)}
                </text>
              )}
              <text className="chart-tick" x={cx} y={height - 12} textAnchor="middle">
                {item.label}
              </text>
            </g>
          );
        })}
      </svg>
      {yLabel && <figcaption className="chart-caption">{yLabel}</figcaption>}
    </figure>
  );
}

// Wykres punktowy z linią trendu (geometrycznie przyciętą do zakresu osi)
export function ScatterChart({ points, xLabel, yLabel, ariaLabel, height = 240 }) {
  if (!points?.length) return null;
  const xs = points.map((p) => p.x);
  const xMax = niceMax(Math.max(...xs, 1));
  const xMin = Math.min(0, ...xs);
  const sortedY = points.map((p) => p.y).sort((a, b) => a - b);
  const yMax = niceMax(sortedY[Math.floor(sortedY.length * 0.97)] || 1);
  const iw = W - PAD.left - PAD.right;
  const ih = height - PAD.top - PAD.bottom;
  const x = (v) => PAD.left + ((v - xMin) / (xMax - xMin)) * iw;
  const y = (v) => PAD.top + ih - (v / yMax) * ih;

  // regresja liniowa + przycięcie odcinka do prostokąta [xMin, xMax] x [0, yMax]
  const n = points.length;
  const mx = points.reduce((a, p) => a + p.x, 0) / n;
  const my = points.reduce((a, p) => a + p.y, 0) / n;
  const sxx = points.reduce((a, p) => a + (p.x - mx) ** 2, 0);
  const slope = sxx ? points.reduce((a, p) => a + (p.x - mx) * (p.y - my), 0) / sxx : 0;
  const intercept = my - slope * mx;
  const clipPoint = (px) => {
    const py = intercept + slope * px;
    if (py < 0 && slope !== 0) return [-intercept / slope, 0];
    if (py > yMax && slope !== 0) return [(yMax - intercept) / slope, yMax];
    return [px, Math.max(0, Math.min(yMax, py))];
  };
  let [lx1, ly1] = clipPoint(xMin);
  let [lx2, ly2] = clipPoint(xMax);
  lx1 = Math.max(xMin, Math.min(xMax, lx1));
  lx2 = Math.max(xMin, Math.min(xMax, lx2));

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={ariaLabel}>
        {ticks(yMax).map((t) => (
          <g key={t}>
            <line className="chart-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text className="chart-tick" x={PAD.left - 8} y={y(t) + 4} textAnchor="end">
              {formatNumber(t, 0)}
            </text>
          </g>
        ))}
        {ticks(xMax - xMin, 5).map((t) => (
          <text key={t} className="chart-tick" x={x(xMin + t)} y={height - 12} textAnchor="middle">
            {formatNumber(xMin + t, 0)}
          </text>
        ))}
        {points.map((p, i) => (
          <circle key={i} cx={x(p.x)} cy={y(Math.min(p.y, yMax))} r={2.4} className="chart-dot" />
        ))}
        <line
          x1={x(lx1)}
          x2={x(lx2)}
          y1={y(ly1)}
          y2={y(ly2)}
          stroke="var(--red)"
          strokeWidth={2}
        />
      </svg>
      <figcaption className="chart-caption">
        {yLabel} względem: {xLabel}. Czerwona linia to trend liniowy (punkty powyżej {formatNumber(yMax, 0)} przycięte do górnej krawędzi).
      </figcaption>
    </figure>
  );
}

// Krzywe ROC: curves { label: {fpr, tpr, auc} }
export function RocChart({ curves, colors, ariaLabel }) {
  const size = 280;
  const pad = 36;
  const inner = size - pad - 12;
  const x = (v) => pad + v * inner;
  const y = (v) => size - pad - v * inner;
  const entries = Object.entries(curves);
  return (
    <figure className="chart chart-square">
      <svg viewBox={`0 0 ${size} ${size}`} role="img" aria-label={ariaLabel}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line className="chart-grid" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
            <line className="chart-grid" x1={x(t)} x2={x(t)} y1={y(0)} y2={y(1)} />
            <text className="chart-tick" x={pad - 6} y={y(t) + 4} textAnchor="end">
              {t}
            </text>
            <text className="chart-tick" x={x(t)} y={size - pad + 16} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--ink-3)" strokeDasharray="4 4" />
        {entries.map(([label, curve]) => (
          <polyline
            key={label}
            fill="none"
            strokeWidth={2.2}
            stroke={colors[label]}
            points={curve.fpr.map((f, i) => `${x(f)},${y(curve.tpr[i])}`).join(' ')}
          />
        ))}
        <text className="chart-tick" x={x(0.5)} y={size - 2} textAnchor="middle">
          odsetek fałszywych alarmów
        </text>
      </svg>
      <Legend
        items={entries.map(([label, curve]) => ({
          label: `${label}, AUC ${formatNumber(curve.auc, 3)}`,
          color: colors[label],
        }))}
      />
    </figure>
  );
}

// Macierz pomyłek: wiersze = prawdziwa klasa, kolumny = przewidziana. Kolor = udział w wierszu.
export function ConfusionMatrix({ matrix, labels }) {
  const id = useId();
  return (
    <div className="confusion" role="table" aria-labelledby={id}>
      <p id={id} className="visually-hidden">
        Macierz pomyłek
      </p>
      <div className="confusion-grid" style={{ gridTemplateColumns: `6.5rem repeat(${labels.length}, 1fr)` }}>
        <span className="confusion-corner">prawdziwa ↓ / model →</span>
        {labels.map((l) => (
          <span key={l} className="confusion-head">
            {l}
          </span>
        ))}
        {matrix.map((row, r) => {
          const total = row.reduce((a, b) => a + b, 0);
          return [
            <span key={`l${r}`} className="confusion-head confusion-side">
              {labels[r]}
            </span>,
            ...row.map((value, c) => {
              const share = total ? value / total : 0;
              return (
                <span
                  key={`${r}-${c}`}
                  className={`confusion-cell ${r === c ? 'is-diagonal' : ''}`}
                  style={{ '--share': share }}
                >
                  <strong className="num">{formatNumber(value, 0)}</strong>
                  <small className="num">{formatNumber(share * 100, 0)}%</small>
                </span>
              );
            }),
          ];
        })}
      </div>
    </div>
  );
}

// Mapa cieplna korelacji (-1..1)
export function Heatmap({ labels, values }) {
  return (
    <div className="heat table-scroll">
      <table>
        <thead>
          <tr>
            <th />
            {labels.map((l) => (
              <th key={l} scope="col">
                <span>{l}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, r) => (
            <tr key={labels[r]}>
              <th scope="row">{labels[r]}</th>
              {row.map((v, c) => (
                <td
                  key={c}
                  className={v == null ? '' : v >= 0 ? 'is-pos' : 'is-neg'}
                  style={{ '--strength': v == null ? 0 : Math.abs(v) }}
                  title={`${labels[r]} i ${labels[c]}: ${formatNumber(v, 2)}`}
                >
                  {v == null ? '' : formatNumber(Math.abs(v) < 0.005 ? 0 : v, 2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// SHAP summary plot (beeswarm): każdy punkt to jeden przypadek, położenie to wpływ cechy na
// prawdopodobieństwo klasy, kolor to wartość cechy (niebieski niska, czerwony wysoka).
export function ShapSummary({ shap }) {
  const rowH = 26;
  const left = 150;
  const right = 16;
  const top = 12;
  const bottom = 34;
  const width = 600;
  const height = top + bottom + rowH * shap.features.length;
  const limit = Math.max(0.05, ...shap.values.flat().map((v) => Math.abs(v)));
  const x = (v) => left + ((v + limit) / (2 * limit)) * (width - left - right);
  const jitter = (r, c) => (((r * 37 + c * 17) % 11) / 10 - 0.5) * (rowH * 0.7);

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Wykres SHAP: wpływ cech na wynik">
        <line className="chart-grid" x1={x(0)} x2={x(0)} y1={top} y2={height - bottom} />
        {shap.features.map((name, c) => {
          const cy = top + rowH * c + rowH / 2;
          return (
            <g key={name}>
              <line className="chart-grid" x1={left} x2={width - right} y1={cy} y2={cy} />
              <text className="chart-tick" x={left - 10} y={cy + 4} textAnchor="end">
                {shap.labels[c]}
              </text>
              {shap.values.map((row, r) => (
                <circle
                  key={r}
                  cx={x(row[c])}
                  cy={cy + jitter(r, c)}
                  r={3}
                  fill={`color-mix(in srgb, var(--red) ${Math.round(shap.ranks[r][c] * 100)}%, var(--series-2))`}
                  fillOpacity={0.8}
                />
              ))}
            </g>
          );
        })}
        {[-limit, 0, limit].map((t) => (
          <text key={t} className="chart-tick" x={x(t)} y={height - 14} textAnchor="middle">
            {formatNumber(t, 2)}
          </text>
        ))}
      </svg>
      <div className="shap-scale" aria-hidden="true">
        <span>niska wartość cechy</span>
        <i />
        <span>wysoka</span>
      </div>
      <figcaption className="chart-caption">
        Wpływ na prawdopodobieństwo klasy „{shap.class}”. Punkty na prawo od zera zwiększają je, na
        lewo zmniejszają. Policzone dla {shap.n_rows} losowych godzin z okresu testowego.
      </figcaption>
    </figure>
  );
}

// Force plot jednego przypadku: wpływ każdej cechy od wartości bazowej do wyniku.
export function ShapForce({ shap }) {
  const items = [...shap.items];
  if (Math.abs(shap.rest) > 0.0005) {
    items.push({ label: 'Pozostałe cechy', value: null, shap: shap.rest });
  }
  const limit = Math.max(0.05, ...items.map((i) => Math.abs(i.shap)));
  const pct = (v) => `${formatNumber(v * 100, 0)}%`;
  return (
    <div className="force">
      <p className="force-line">
        Średnio model daje klasie „{shap.class}” <strong>{pct(shap.base)}</strong>. Dla tych danych
        wychodzi <strong>{pct(shap.output)}</strong>. Poniżej widać, co przesunęło wynik.
      </p>
      <ul className="force-list">
        {items.map((item) => (
          <li key={item.label}>
            <span className="force-name">
              {item.label}
              {item.value != null && <small className="num"> {formatNumber(item.value, 1)}</small>}
            </span>
            <span className="force-track">
              <span
                className={`force-bar ${item.shap >= 0 ? 'is-up' : 'is-down'}`}
                style={{
                  width: `${(Math.abs(item.shap) / limit) * 50}%`,
                  [item.shap >= 0 ? 'left' : 'right']: '50%',
                }}
              />
            </span>
            <span className="num force-val">
              {item.shap >= 0 ? '+' : '−'}
              {formatNumber(Math.abs(item.shap) * 100, 1)} pp
            </span>
          </li>
        ))}
      </ul>
      <p className="footnote">
        pp to punkty procentowe prawdopodobieństwa. Czerwone pchają wynik w stronę tej klasy,
        niebieskie od niej odciągają (wartości SHAP).
      </p>
    </div>
  );
}
