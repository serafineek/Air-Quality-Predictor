import { useEffect, useState } from 'react';
import CitySearch from '../components/CitySearch';
import LoadingSpinner from '../components/LoadingSpinner';
import { ColumnChart, Heatmap, ScatterChart } from '../components/Charts';
import { useActiveLocation } from '../context/LocationContext';
import api from '../api/axios';
import { apiError, formatDate, formatNumber } from '../lib/air';
import '../styles/Insights.css';

function strength(value) {
  const v = Math.abs(value ?? 0);
  if (v >= 0.6) return 'silna';
  if (v >= 0.3) return 'umiarkowana';
  if (v >= 0.1) return 'słaba';
  return 'pomijalna';
}

function Correlations({ embedded = false }) {
  const { location, selectLocation } = useActiveLocation();
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError('');
    api
      .get('/data/correlations', {
        params: { lat: location.latitude, lon: location.longitude, city: location.name },
        timeout: 180000,
      })
      .then((res) => !cancelled && setData(res.data))
      .catch((err) => {
        if (cancelled) return;
        setData(null);
        setError(apiError(err, 'Nie udało się policzyć korelacji.'));
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [location.latitude, location.longitude]);

  const content = (
    <>
      {!embedded && (
        <div className="page-head">
          <h1>Korelacje</h1>
        </div>
      )}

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
      </div>

      {loading && <LoadingSpinner text="Liczenie…" />}
      {error && !loading && (
        <div className="notice" role="alert">
          <p>{error}</p>
        </div>
      )}

      {data && !loading && (
        <div className="insight-body">
          {data.source && (
            <p className="insight-summary">
              <strong>{data.source.city || location.name}</strong>
              {data.source.city && data.source.city !== location.name && data.source.distance_km != null
                ? ` (${formatNumber(data.source.distance_km, 0)} km od ${location.name})`
                : ''}{' '}
              ({data.source.pm2_5_source}) · {formatNumber(data.n_hours, 0)} godz. (
              {formatDate(data.source.period_start)} - {formatDate(data.source.period_end)}).
            </p>
          )}
          <section className="insight-section">
            <h2>Korelacja z PM2.5</h2>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Czynnik</th>
                    <th scope="col">Pearson</th>
                    <th scope="col">Spearman</th>
                    <th scope="col">Siła</th>
                  </tr>
                </thead>
                <tbody>
                  {data.with_pm25.map((row) => (
                    <tr key={row.feature}>
                      <td>{row.label}</td>
                      <td>{formatNumber(row.pearson, 2)}</td>
                      <td>{formatNumber(row.spearman, 2)}</td>
                      <td>
                        {strength(row.spearman)}
                        {row.spearman < 0 ? ' (ujemna)' : ''}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="insight-pair">
            <section className="insight-section">
              <h2>Wiatr a PM2.5</h2>
              <ColumnChart
                items={data.by_wind.map((b) => ({
                  label: b.bin,
                  value: b.mean,
                  color: 'var(--series-2)',
                }))}
                yLabel="PM2.5 (µg/m³)"
                ariaLabel="PM2.5 według wiatru"
              />
            </section>
            <section className="insight-section">
              <h2>Temperatura a PM2.5</h2>
              <ColumnChart
                items={data.by_temperature.map((b) => ({
                  label: b.bin,
                  value: b.mean,
                  color: 'var(--series-1)',
                }))}
                yLabel="PM2.5 (µg/m³)"
                ariaLabel="PM2.5 według temperatury"
              />
            </section>
          </div>

          <div className="insight-pair">
            <section className="insight-section">
              <h2>Wiatr - rozrzut</h2>
              <ScatterChart
                points={data.scatter.wind}
                xLabel="wiatr (km/h)"
                yLabel="PM2.5 (µg/m³)"
                ariaLabel="Wiatr i PM2.5"
              />
            </section>
            <section className="insight-section">
              <h2>Temperatura - rozrzut</h2>
              <ScatterChart
                points={data.scatter.temperature}
                xLabel="temperatura (°C)"
                yLabel="PM2.5 (µg/m³)"
                ariaLabel="Temperatura i PM2.5"
              />
            </section>
          </div>

          <section className="insight-section">
            <h2>Godziny powyżej 35 µg/m³ według wiatru (km/h)</h2>
            <ColumnChart
              items={data.by_wind.map((b) => ({
                label: b.bin,
                value: (b.share_over_35 ?? 0) * 100,
                color: 'var(--red)',
              }))}
              valueFormat={(v) => `${formatNumber(v, 0)}%`}
              yLabel="% godzin przy danym wietrze (km/h)"
              ariaLabel="Udział godzin powyżej 35 µg/m³ według prędkości wiatru"
            />
          </section>

          <section className="insight-section">
            <h2>Macierz korelacji</h2>
            <Heatmap labels={data.matrix.labels} values={data.matrix.values} />
          </section>
        </div>
      )}
    </>
  );

  return embedded ? content : <div className="page">{content}</div>;
}

export default Correlations;