import { useCallback, useEffect, useRef, useState } from 'react';
import { FiChevronLeft, FiChevronRight } from 'react-icons/fi';
import LoadingSpinner from './LoadingSpinner';
import api from '../api/axios';
import {
  LEVEL_KEYS,
  LEVELS,
  apiError,
  formatConfidence,
  formatNumber,
  formatPercent,
  shortDate,
  weatherLabel,
  weekdayName,
} from '../lib/air';
import '../styles/ForecastStrip.css';

const FORECAST_DAY_COUNT = 5;

function localIsoDate(offsetDays = 0) {
  const d = new Date();
  d.setDate(d.getDate() + offsetDays);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function dayName(date) {
  if (date === localIsoDate(0)) return 'Dziś';
  if (date === localIsoDate(1)) return 'Jutro';
  return weekdayName(date);
}

function hourLabel(iso) {
  return iso && iso.length >= 16 ? iso.slice(11, 16) : '';
}

function ShortTermStrip({ items }) {
  if (!items?.length) return null;
  const baseHour = hourLabel(items[0]?.base_time);
  return (
    <div className="short-term-wrap" aria-label="Prognoza godzinowa na najbliższe godziny">
      <h3 className="short-term-title">
        Najbliższe godziny (odczyt godzinowy{baseHour ? `, bazowy pomiar ${baseHour}` : ''})
      </h3>
      <ul className="short-term-grid">
        {items.map((item) => {
          const { model } = item;
          const prob = model.probabilities[model.predicted_class];
          return (
            <li key={item.horizon_hours} className="short-card" data-level={model.predicted_key}>
              <div className="short-card-head">
                <span className="short-horizon">+{item.horizon_hours} h</span>
                <span className="short-time num">{hourLabel(item.time)}</span>
              </div>
              <p className="short-level">{model.predicted_class}</p>
              <div className="prob-bar" aria-hidden="true">
                {LEVEL_KEYS.map((key) => (
                  <span
                    key={key}
                    data-level={key}
                    style={{ width: `${(model.probabilities[LEVELS[key].label] ?? 0) * 100}%` }}
                  />
                ))}
              </div>
              <p className="day-caption">Pewność: {formatConfidence(prob)}</p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function DayCard({ day }) {
  const level = day.model
    ? { key: day.model.predicted_key, label: day.model.predicted_class }
    : day.cams_level
      ? { key: day.cams_level.key, label: day.cams_level.label }
      : null;
  const classProb = day.model ? day.model.probabilities[day.model.predicted_class] : null;

  return (
    <li className="day-card" data-level={level?.key}>
      <div>
        <h3 className="day-name">{dayName(day.date)}</h3>
        <p className="day-date num">{shortDate(day.date)}</p>
      </div>

      <div>
        <p className="day-weather">{weatherLabel(day.weather_code)}</p>
        <p className="day-temp">
          {formatNumber(day.temp_min, 0)}° / {formatNumber(day.temp_max, 0)}°
        </p>
      </div>

      <div className="day-air">
        {day.model ? (
          <>
            <p className="day-level">{level.label}</p>
            <div
              className="prob-bar"
              role="img"
              aria-label={LEVEL_KEYS.map(
                (key) =>
                  `${LEVELS[key].label}: ${formatPercent(day.model.probabilities[LEVELS[key].label])}`
              ).join(', ')}
            >
              {LEVEL_KEYS.map((key) => (
                <span
                  key={key}
                  data-level={key}
                  style={{ width: `${(day.model.probabilities[LEVELS[key].label] ?? 0) * 100}%` }}
                />
              ))}
            </div>
            <p className="day-caption">Pewność: {formatConfidence(classProb)}</p>
          </>
        ) : day.cams_level ? (
          <>
            <p className="day-level">{day.cams_level.label}</p>
            <p className="day-caption">
              CAMS{day.cams_pm2_5 != null ? ` (~${formatNumber(day.cams_pm2_5, 0)} µg/m³)` : ''}
            </p>
          </>
        ) : (
          <p className="day-level is-empty">—</p>
        )}
      </div>

      <dl className="day-facts">
        <div>
          <dt>Wiatr</dt>
          <dd className="num">{formatNumber(day.wind_speed, 0)} km/h</dd>
        </div>
        <div>
          <dt>Wilgotność</dt>
          <dd className="num">{formatNumber(day.humidity, 0)}%</dd>
        </div>
        <div>
          <dt>Ciśnienie</dt>
          <dd className="num">{formatNumber(day.pressure, 0)} hPa</dd>
        </div>
        <div>
          <dt>Opady</dt>
          <dd className="num">{formatNumber(day.precipitation, 1)} mm</dd>
        </div>
      </dl>
    </li>
  );
}

function ForecastStrip({ latitude, longitude }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);
  const [edges, setEdges] = useState({ start: true, end: false });

  const trackRef = useRef(null);
  const drag = useRef({ active: false, startX: 0, startScroll: 0 });

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setLoading(true);
    setError('');
    api
      .get('/air/forecast', { params: { lat: latitude, lon: longitude } })
      .then((res) => {
        if (!cancelled) setData(res.data);
      })
      .catch((err) => {
        if (cancelled) return;
        setData(null);
        setError(apiError(err, 'Nie udało się pobrać prognozy.'));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [latitude, longitude, reloadKey]);

  const updateEdges = useCallback(() => {
    const track = trackRef.current;
    if (!track) return;
    setEdges({
      start: track.scrollLeft <= 2,
      end: track.scrollLeft + track.clientWidth >= track.scrollWidth - 2,
    });
  }, []);

  useEffect(() => {
    updateEdges();
    window.addEventListener('resize', updateEdges);
    return () => window.removeEventListener('resize', updateEdges);
  }, [data, updateEdges]);

  const scrollByPage = (direction) => {
    const track = trackRef.current;
    if (!track) return;
    track.scrollBy({ left: direction * track.clientWidth * 0.8, behavior: 'smooth' });
  };

  const handlePointerDown = (e) => {
    if (e.pointerType !== 'mouse' || e.button !== 0) return;
    drag.current = { active: true, startX: e.clientX, startScroll: trackRef.current.scrollLeft };
    trackRef.current.classList.add('is-dragging');
  };

  const handlePointerMove = (e) => {
    if (!drag.current.active) return;
    trackRef.current.scrollLeft = drag.current.startScroll - (e.clientX - drag.current.startX);
  };

  const endDrag = () => {
    if (!drag.current.active) return;
    drag.current.active = false;
    trackRef.current.classList.remove('is-dragging');
  };

  const days = (data?.days ?? []).slice(0, FORECAST_DAY_COUNT);
  const shortTerm = data?.short_term ?? [];

  return (
    <section className="forecast" aria-labelledby="forecast-title">
      <ShortTermStrip items={shortTerm} />

      <div className="forecast-head">
        <h2 id="forecast-title">Prognoza dobowa — 5 dni</h2>

        {days.length > 0 && (
          <div className="forecast-nav">
            <button
              type="button"
              onClick={() => scrollByPage(-1)}
              disabled={edges.start}
              aria-label="Wcześniejsze dni"
            >
              <FiChevronLeft />
            </button>
            <button
              type="button"
              onClick={() => scrollByPage(1)}
              disabled={edges.end}
              aria-label="Późniejsze dni"
            >
              <FiChevronRight />
            </button>
          </div>
        )}
      </div>

      {loading && !data && <LoadingSpinner text="Pobieram prognozę…" />}

      {error && !loading && (
        <div className="notice" role="alert">
          <p>{error}</p>
          <button
            type="button"
            className="btn btn-quiet btn-small"
            onClick={() => setReloadKey((k) => k + 1)}
          >
            Spróbuj ponownie
          </button>
        </div>
      )}

      {days.length > 0 && (
        <ul
          className="forecast-track"
          ref={trackRef}
          tabIndex={0}
          aria-label="Prognoza na 5 dni"
          onScroll={updateEdges}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerLeave={endDrag}
          onPointerCancel={endDrag}
        >
          {days.map((day) => (
            <DayCard key={day.date} day={day} />
          ))}
        </ul>
      )}
    </section>
  );
}

export default ForecastStrip;