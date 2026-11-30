import { useEffect, useState } from 'react';
import CitySearch from '../components/CitySearch';
import LoadingSpinner from '../components/LoadingSpinner';
import { ColumnChart, Legend, LineChart } from '../components/Charts';
import { useActiveLocation } from '../context/LocationContext';
import api from '../api/axios';
import { LEVEL_KEYS, LEVELS, apiError, formatDate, formatNumber, formatPercent } from '../lib/air';
import '../styles/Insights.css';

const YEAR_OPTIONS = [2, 3, 4, 5];

// Najnowszy rok jest czerwony, starsze coraz bledsze.
const YEAR_COLORS = ['var(--red)', 'var(--series-1)', 'var(--series-2)', 'var(--series-3)', 'var(--moderate)'];

function History() {
  const { location, selectLocation } = useActiveLocation();
  const [years, setYears] = useState(3);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError('');
    api
      .get('/data/history', {
        params: { lat: location.latitude, lon: location.longitude, years },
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
  }, [location.latitude, location.longitude, years]);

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

  const worst = [...yearList].sort((a, b) => b.mean - a.mean)[0];
  const best = [...yearList].sort((a, b) => a.mean - b.mean)[0];

  return (
    <div className="page">
      <div className="page-head">
        <h1>Historia</h1>
        <p>
          Jak wyglądał pył PM2.5 w ostatnich latach w wybranym miejscu. Te same dane uczą modele,
          więc to także podgląd tego, czego się uczą.
        </p>
      </div>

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

      {loading && <LoadingSpinner text="Pobieram kilka lat danych z Open-Meteo…" />}

      {error && !loading && (
        <div className="notice" role="alert">
          <p>{error}</p>
        </div>
      )}

      {data && !loading && (
        <div className="insight-body">
          {data.source && (
            <p className="insight-summary">
              Dane: <strong>{data.source.pm2_5_source}</strong>, miasto{' '}
              <strong>{data.source.city}</strong> ({formatNumber(data.n_rows, 0)} godzin z{' '}
              {data.source.dataset_file}). Ten sam zbiór co w zakładce Korelacje i Statystyki.
            </p>
          )}
          <p className="insight-summary">
            Dane z okresu {formatDate(data.period_start)} do {formatDate(data.period_end)}.{' '}
            {worst && best && worst.year !== best.year && (
              <>
                Najgorszy był rok <strong>{worst.year}</strong> (średnio {formatNumber(worst.mean)}{' '}
                µg/m³), najczystszy <strong>{best.year}</strong> ({formatNumber(best.mean)} µg/m³).{' '}
              </>
            )}
            {data.trend && (
              <>
                Od {data.trend.from_year} do {data.trend.to_year} średnie stężenie{' '}
                {data.trend.change_pct > 0 ? 'wzrosło' : 'spadło'} o{' '}
                <strong>{formatNumber(Math.abs(data.trend.change_pct))}%</strong>.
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
            <p className="footnote">
              Średnie dobowe z modelu CAMS. Rok niepełny (pierwszy lub bieżący) ma mniej dni, więc
              liczby dni nie są wprost porównywalne.
            </p>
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
            <p className="insight-lede">
              Średnie PM2.5 w kolejnych miesiącach. Zimą pył rośnie przez ogrzewanie domów, latem
              spada.
            </p>
            <LineChart
              categories={data.months}
              series={monthlySeries}
              yLabel="µg/m³, średnia miesięczna"
              ariaLabel="Średnie miesięczne PM2.5 w poszczególnych latach"
            />
            <Legend items={monthlySeries.map((s) => ({ label: s.label, color: s.color, dashed: s.dashed }))} />
            <p className="insight-note">
              Sezon grzewczy (X–III): średnio <strong>{formatNumber(data.season.heating)} µg/m³</strong>
              , reszta roku: <strong>{formatNumber(data.season.other)} µg/m³</strong>.
            </p>
          </section>

          <div className="insight-pair">
            <section className="insight-section">
              <h2>Pora doby</h2>
              <p className="insight-lede">Wieczorem rośnie, bo wtedy działają piece i ruch.</p>
              <ColumnChart
                items={data.by_hour.map((v, h) => ({
                  label: h % 3 === 0 ? String(h) : '',
                  value: v,
                  color: 'var(--series-2)',
                }))}
                yLabel="µg/m³ według godziny"
                ariaLabel="Średnie PM2.5 według godziny doby"
              />
            </section>
            <section className="insight-section">
              <h2>Dzień tygodnia</h2>
              <p className="insight-lede">Różnice między dniami są zwykle niewielkie.</p>
              <ColumnChart
                items={data.by_weekday.map((v, d) => ({
                  label: data.weekdays[d],
                  value: v,
                  color: 'var(--series-1)',
                }))}
                yLabel="µg/m³ według dnia tygodnia"
                ariaLabel="Średnie PM2.5 według dnia tygodnia"
              />
            </section>
          </div>
        </div>
      )}
    </div>
  );
}

export default History;
