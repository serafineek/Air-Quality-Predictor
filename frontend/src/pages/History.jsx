import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import CitySearch from '../components/CitySearch';
import LoadingSpinner from '../components/LoadingSpinner';
import { ColumnChart, Legend, LineChart } from '../components/Charts';
import { useActiveLocation } from '../context/LocationContext';
import Correlations from './Correlations';
import api from '../api/axios';
import { LEVEL_KEYS, LEVELS, apiError, formatDate, formatNumber, formatPercent } from '../lib/air';
import '../styles/Insights.css';

const YEAR_OPTIONS = [2, 3, 4, 5];

// Najnowszy rok jest czerwony, starsze coraz bledsze.
const YEAR_COLORS = ['var(--red)', 'var(--series-1)', 'var(--series-2)', 'var(--series-3)', 'var(--moderate)'];

function History() {
  const [searchParams, setSearchParams] = useSearchParams();
  const tab = searchParams.get('tab') === 'correlations' ? 'correlations' : 'history';
  const { location, selectLocation } = useActiveLocation();
  const [years, setYears] = useState(3);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (tab !== 'history') return undefined;
    let cancelled = false;
    setLoading(true);
    setError('');
    api
      .get('/data/history', {
        params: { lat: location.latitude, lon: location.longitude, years, city: location.name },
        timeout: 180000,
      })
      .then((res) => !cancelled && setData(res.data))
      .catch((err) => {
        if (cancelled) return;
        setData(null);
        setError(apiError(err, 'Nie udało się pobrać danych historycznych.'));
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [location.latitude, location.longitude, years, tab]);

  const setTab = (next) => {
    setSearchParams(next === 'history' ? {} : { tab: next }, { replace: true });
  };

  const yearList = data?.years ?? [];
  const newestFirst = [...yearList].sort((a, b) => b.year - a.year);
  const colorOf = (year) => YEAR_COLORS[newestFirst.findIndex((y) => y.year === year) % YEAR_COLORS.length];

  const monthlySeries = data
    ? [
        ...newestFirst
          .map((y) => ({
            label: String(y.year),
            color: colorOf(y.year),
            values: data.monthly[String(y.year)] ?? [],
          }))
          .reverse(),
        { label: 'średnia z lat', color: 'var(--ink-3)', dashed: true, width: 1.8, values: data.typical_month },
      ]
    : [];

  const fullYears = yearList.filter((y) => y.days >= 300);
  const rankPool = fullYears.length >= 2 ? fullYears : yearList;
  const worst = [...rankPool].sort((a, b) => b.mean - a.mean)[0];
  const best = [...rankPool].sort((a, b) => a.mean - b.mean)[0];

  return (
    <div className="page">
      <div className="page-head">
        <h1>Dane i historia</h1>
      </div>

      <div className="tabs page-tabs" role="tablist" aria-label="Widok danych">
        <button
          type="button"
          className="tab"
          role="tab"
          aria-selected={tab === 'history'}
          aria-pressed={tab === 'history'}
          onClick={() => setTab('history')}
        >
          Historia PM2.5
        </button>
        <button
          type="button"
          className="tab"
          role="tab"
          aria-selected={tab === 'correlations'}
          aria-pressed={tab === 'correlations'}
          onClick={() => setTab('correlations')}
        >
          Korelacje
        </button>
      </div>

      {tab === 'correlations' ? (
        <Correlations embedded />
      ) : (
        <>
          <div className="insight-controls">
            <div className="insight-place">
              <span className="field-label">Miejsce</span>
              <p>
                <strong>{location.name}</strong>
              </p>
            </div>
            <div className="insight-search">
              <CitySearch onSelectCity={selectLocation} placeholder="Zmień lokalizację" />
            </div>
            <div className="field insight-years">
              <label htmlFor="years">Liczba lat</label>
              <select id="years" value={years} onChange={(e) => setYears(Number(e.target.value))}>
                {YEAR_OPTIONS.map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {loading && <LoadingSpinner text="Pobieram dane historyczne…" />}

          {error && !loading && (
            <div className="notice" role="alert">
              <p>{error}</p>
            </div>
          )}

          {data && !loading && (
            <div className="insight-body">
              <p className="insight-summary">
                {data.source && (
                  <>
                    <strong>{data.source.city}</strong>
                    {data.source.city !== location.name && data.source.distance_km != null
                      ? ` (${formatNumber(data.source.distance_km, 0)} km od ${location.name})`
                      : ''}{' '}
                    ({data.source.pm2_5_source}, {formatNumber(data.n_hours, 0)} godz. ·{' '}
                    {formatDate(data.period_start)} - {formatDate(data.period_end)}).{' '}
                  </>
                )}
                {worst && best && worst.year !== best.year && (
                  <>
                    Najgorszy rok: <strong>{worst.year}</strong> ({formatNumber(worst.mean)} µg/m³),
                    najczystszy: <strong>{best.year}</strong> ({formatNumber(best.mean)} µg/m³).{' '}
                  </>
                )}
                {data.trend && (
                  <>
                    Zmiana {data.trend.from_year}–{data.trend.to_year}:{' '}
                    <strong>
                      {data.trend.change_pct > 0 ? '+' : data.trend.change_pct < 0 ? '−' : ''}
                      {formatNumber(Math.abs(data.trend.change_pct))}%
                    </strong>
                    .
                  </>
                )}
              </p>

              <section className="insight-section">
                <h2>Rok po roku</h2>
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th scope="col">Rok</th>
                        <th scope="col">Średnie PM2.5</th>
                        <th scope="col">Mediana</th>
                        <th scope="col">95. percentyl</th>
                        <th scope="col">Najgorszy dzień</th>
                        <th scope="col">Dni &gt; 15</th>
                        <th scope="col">Dni &gt; 35</th>
                      </tr>
                    </thead>
                    <tbody>
                      {yearList.map((y) => (
                        <tr key={y.year}>
                          <td>
                            <span className="year-dot" style={{ background: colorOf(y.year) }} />
                            {y.year}
                          </td>
                          <td>{formatNumber(y.mean)} µg/m³</td>
                          <td>{formatNumber(y.median)}</td>
                          <td>{formatNumber(y.p95)}</td>
                          <td>
                            {formatNumber(y.max_day, 0)} ({formatDate(y.max_date)})
                          </td>
                          <td>{y.days_over_15}</td>
                          <td>{y.days_over_35}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="insight-section">
                <h2>Udział dni według jakości powietrza</h2>
                <ul className="share-list">
                  {yearList.map((y) => (
                    <li key={y.year}>
                      <span className="share-year num">{y.year}</span>
                      <span className="share-bar" role="img" aria-label={`Rok ${y.year}`}>
                        {LEVEL_KEYS.map((key) => (
                          <span
                            key={key}
                            data-level={key}
                            style={{ width: `${(y.shares[LEVELS[key].label] ?? 0) * 100}%` }}
                            title={`${LEVELS[key].label}: ${formatPercent(y.shares[LEVELS[key].label])}`}
                          />
                        ))}
                      </span>
                      <span className="share-note num">
                        {formatPercent(y.shares[LEVELS.good.label])} dobrych
                      </span>
                    </li>
                  ))}
                </ul>
                <Legend
                  items={LEVEL_KEYS.map((key) => ({
                    label: LEVELS[key].label,
                    color: `var(--${key === 'hazardous' ? 'hazard' : key})`,
                  }))}
                />
              </section>

              <section className="insight-section">
                <h2>Przebieg roku</h2>
                <LineChart
                  categories={data.months}
                  series={monthlySeries}
                  yLabel="µg/m³, średnia miesięczna"
                  ariaLabel="Średnie miesięczne PM2.5 w poszczególnych latach"
                />
                <Legend
                  items={monthlySeries.map((s) => ({
                    label: s.label,
                    color: s.color,
                    dashed: s.dashed,
                  }))}
                />
                <p className="insight-note">
                  Sezon grzewczy (X–III): <strong>{formatNumber(data.season.heating)} µg/m³</strong>{' '}
                  · reszta roku: <strong>{formatNumber(data.season.other)} µg/m³</strong>.
                </p>
              </section>

              {data.time_series && (
                <section className="insight-section">
                  <h2>Analiza szeregu czasowego - średnie ruchome i ruchy kierunkowe</h2>
                  <p className="insight-lede">
                    Dobowe PM2.5 wygładzone zwykłą średnią ruchomą (SMA 7 i 30 dni) oraz wykładniczą
                    (EMA 7 dni) z ostatnich {data.time_series.moving_averages.days} dni.
                  </p>
                  <LineChart
                    categories={data.time_series.moving_averages.labels}
                    series={[
                      {
                        label: 'PM2.5 dobowe',
                        color: 'var(--rule-strong, var(--ink-3))',
                        width: 1.2,
                        values: data.time_series.moving_averages.raw,
                      },
                      {
                        label: 'SMA 7 dni (zwykła)',
                        color: 'var(--series-1)',
                        width: 2.1,
                        values: data.time_series.moving_averages.sma7,
                      },
                      {
                        label: 'EMA 7 dni (wykładnicza)',
                        color: 'var(--moderate)',
                        width: 1.9,
                        dashed: true,
                        values: data.time_series.moving_averages.ema7,
                      },
                      {
                        label: 'SMA 30 dni (trend)',
                        color: 'var(--red)',
                        width: 2.3,
                        values: data.time_series.moving_averages.sma30,
                      },
                    ]}
                    yLabel="µg/m³, średnia dobowa i średnie ruchome"
                    ariaLabel="Szereg czasowy PM2.5 ze średnimi ruchomymi SMA 7, SMA 30 i EMA 7"
                  />
                  <Legend
                    items={[
                      { label: 'PM2.5 dobowe', color: 'var(--ink-3)' },
                      { label: 'SMA 7 dni (zwykła)', color: 'var(--series-1)' },
                      { label: 'EMA 7 dni (wykładnicza)', color: 'var(--moderate)', dashed: true },
                      { label: 'SMA 30 dni (trend)', color: 'var(--red)' },
                    ]}
                  />

                  <div className="insight-pair" style={{ marginTop: '1.5rem' }}>
                    <div>
                      <h3>Ruchy kierunkowe (dzień do dnia)</h3>
                      <div className="table-scroll">
                        <table className="data-table">
                          <tbody>
                            <tr>
                              <td>Dni wzrostowe (&gt; +1 µg/m³)</td>
                              <td className="num">
                                <strong>{formatPercent(data.time_series.directional.up_pct)}</strong> (
                                {data.time_series.directional.up_days} dni, śr. +
                                {formatNumber(data.time_series.directional.avg_up_delta)} µg/m³)
                              </td>
                            </tr>
                            <tr>
                              <td>Dni spadkowe (&lt; -1 µg/m³)</td>
                              <td className="num">
                                <strong>{formatPercent(data.time_series.directional.down_pct)}</strong> (
                                {data.time_series.directional.down_days} dni, śr. -
                                {formatNumber(data.time_series.directional.avg_down_delta)} µg/m³)
                              </td>
                            </tr>
                            <tr>
                              <td>Stabilizacja (±1 µg/m³)</td>
                              <td className="num">
                                <strong>{formatPercent(data.time_series.directional.flat_pct)}</strong> (
                                {data.time_series.directional.flat_days} dni)
                              </td>
                            </tr>
                            <tr>
                              <td>Najdłuższa seria wzrostów / spadków</td>
                              <td className="num">
                                <strong>{data.time_series.directional.max_up_streak}</strong> /{' '}
                                <strong>{data.time_series.directional.max_down_streak}</strong> dni
                              </td>
                            </tr>
                            <tr>
                              <td>Utrzymanie kierunku (kolejny dzień)</td>
                              <td className="num">
                                <strong>
                                  {formatPercent(data.time_series.directional.direction_persistence_pct)}
                                </strong>
                              </td>
                            </tr>
                            <tr>
                              <td>Dni powyżej średniej SMA-30</td>
                              <td className="num">
                                <strong>
                                  {formatPercent(data.time_series.directional.above_sma30_pct)}
                                </strong>
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {data.time_series.autocorrelation?.length > 0 && (
                      <div>
                        <h3>Autokorelacja szeregu (ACF)</h3>
                        <ColumnChart
                          items={data.time_series.autocorrelation.map((a) => ({
                            label: a.label,
                            value: Math.max(0, a.value ?? 0),
                            color: 'var(--series-1)',
                          }))}
                          yMax={1}
                          yLabel="korelacja r (0-1) z opóźnionym odczytem PM2.5"
                          ariaLabel="Autokorelacja szeregu czasowego PM2.5"
                          valueFormat={(v) => formatNumber(v, 2)}
                        />
                      </div>
                    )}
                  </div>
                </section>
              )}

              <div className="insight-pair">
                <section className="insight-section">
                  <h2>Pora doby</h2>
                  <ColumnChart
                    items={data.by_hour.map((v, h) => ({
                      label: h % 3 === 0 ? String(h) : '',
                      value: v,
                      color: 'var(--series-2)',
                    }))}
                    yLabel="µg/m³"
                    ariaLabel="Średnie PM2.5 według godziny doby"
                  />
                </section>
                <section className="insight-section">
                  <h2>Dzień tygodnia</h2>
                  <ColumnChart
                    items={data.by_weekday.map((v, d) => ({
                      label: data.weekdays[d],
                      value: v,
                      color: 'var(--series-1)',
                    }))}
                    yLabel="µg/m³"
                    ariaLabel="Średnie PM2.5 według dnia tygodnia"
                  />
                </section>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default History;
