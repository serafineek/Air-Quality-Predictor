import { useEffect, useState } from 'react';
import { formatNumber } from '../lib/air';
import '../styles/AirScale.css';

const SCALE_MAX = 60;

// Linijka PM2.5 z progami; znacznik raz "dojeżdża" do wartości po załadowaniu.
function AirScale({ value, thresholds }) {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const id = requestAnimationFrame(() => setReady(true));
    return () => cancelAnimationFrame(id);
  }, []);

  const { good_max: goodMax, moderate_max: moderateMax } = thresholds;
  const goodEnd = (goodMax / SCALE_MAX) * 100;
  const moderateEnd = (moderateMax / SCALE_MAX) * 100;
  const clamped = Math.min(Math.max(value ?? 0, 0), SCALE_MAX);
  const position = (clamped / SCALE_MAX) * 100;

  return (
    <div
      className="air-scale"
      role="img"
      aria-label={`PM2.5: ${formatNumber(value)} µg/m³. Progi: ${goodMax} i ${moderateMax} µg/m³.`}
    >
      <div className="air-scale-track">
        <span className="zone" data-level="good" style={{ width: `${goodEnd}%` }} />
        <span
          className="zone"
          data-level="moderate"
          style={{ width: `${moderateEnd - goodEnd}%` }}
        />
        <span className="zone" data-level="hazardous" style={{ width: `${100 - moderateEnd}%` }} />
        <span className="air-scale-marker" style={{ left: ready ? `${position}%` : '0%' }} />
      </div>
      <div className="air-scale-ticks" aria-hidden="true">
        <span style={{ left: 0 }}>0</span>
        <span style={{ left: `${goodEnd}%` }}>{goodMax}</span>
        <span style={{ left: `${moderateEnd}%` }}>{moderateMax}</span>
        <span style={{ left: '100%' }}>{SCALE_MAX}+ µg/m³</span>
      </div>
    </div>
  );
}

export default AirScale;
