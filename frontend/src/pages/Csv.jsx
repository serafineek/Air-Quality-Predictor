import { useState } from 'react';
import { Link } from 'react-router-dom';
import BarList from '../components/BarList';
import api from '../api/axios';
import { downloadCsv } from '../lib/csv';
import { LEVEL_KEYS, LEVELS, apiError, formatNumber, formatPercent } from '../lib/air';
import '../styles/Analysis.css';
import '../styles/Insights.css';

const PREVIEW_ROWS = 100;

function Csv({ embedded = false }) {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [noModel, setNoModel] = useState(false);

  const classify = async (e) => {
    e.preventDefault();
    if (!file) {
      setError('Wybierz plik CSV.');
      return;
    }
    setBusy(true);
    setError('');
    setNoModel(false);
    try {
      const form = new FormData();
      form.append('file', file);
      const { data } = await api.post('/ml/classify-csv', form, { timeout: 120000 });
      setResult(data);
    } catch (err) {
      setResult(null);
      if (err.response?.status === 404) setNoModel(true);
      else setError(apiError(err, 'Nie udało się sklasyfikować pliku.'));
    } finally {
      setBusy(false);
    }
  };

  const exportResults = () =>
    downloadCsv(
      'wyniki-klasyfikacji.csv',
      ['wiersz', 'time', 'temperature', 'humidity', 'wind_speed', 'pressure', 'klasa', 'p_dobry', 'p_umiarkowany', 'p_niebezpieczny'],
      result.rows.map((r) => [
        r.row, r.time, r.temperature, r.humidity, r.wind_speed, r.pressure,
        r.predicted_class, r.p_good, r.p_moderate, r.p_hazardous,
      ])
    );

  const downloadTemplate = () =>
    downloadCsv(
      'szablon-pogoda.csv',
      ['time', 'temperature', 'humidity', 'wind_speed', 'pressure'],
      [
        ['2026-01-15 08:00', -6.5, 88, 1.8, 1031],
        ['2026-01-15 14:00', -2.1, 74, 6.4, 1027],
        ['2026-07-15 14:00', 27.3, 41, 11.2, 1009],
      ]
    );

  const content = (
    <>
      {!embedded && (
        <div className="page-head">
          <h1>Pliki CSV</h1>
        </div>
      )}

      <form className="panel csv-form" onSubmit={classify}>
        <h2>Masowa klasyfikacja CSV</h2>
        <div className="field">
          <label htmlFor="csv-file">Plik CSV</label>
          <input
            id="csv-file"
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </div>
        <p className="footnote">
          Kolumny: <code>temperature</code>, <code>humidity</code>, <code>wind_speed</code>,{' '}
          <code>pressure</code> (opcjonalnie <code>time</code>, <code>wind_direction</code>,{' '}
          <code>precipitation</code>, <code>cloud_cover</code>). Gdy brak <code>time</code>, używany
          jest bieżący czas polski (sezon grzewczy i pora doby). Maks. 5000 wierszy.
        </p>
        <div className="train-actions">
          <button type="submit" className="btn" disabled={busy || !file}>
            {busy ? 'Klasyfikuję…' : 'Sklasyfikuj plik'}
          </button>
          <button type="button" className="btn btn-quiet" onClick={downloadTemplate}>
            Pobierz szablon CSV
          </button>
        </div>
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
        {noModel && (
          <p className="form-error" role="alert">
            Najpierw wytrenuj model w zakładce <Link to="/models?tab=train">Trening</Link>.
          </p>
        )}
      </form>

      {result && (
        <section className="insight-section csv-results">
          <h2>Wyniki</h2>
          <p className="insight-lede">
            Sklasyfikowano {formatNumber(result.n_rows, 0)} wierszy modelem {result.algorithm_label}
            {result.n_skipped > 0 && `, pominięto ${result.n_skipped} z brakami danych`}
            {result.truncated && ' (wczytano tylko pierwsze 5000 wierszy)'}.
          </p>
          <BarList
            items={LEVEL_KEYS.map((key) => ({
              key,
              label: LEVELS[key].label,
              value: result.summary[LEVELS[key].label] / result.n_rows,
              display: `${formatNumber(result.summary[LEVELS[key].label], 0)} (${formatPercent(
                result.summary[LEVELS[key].label] / result.n_rows
              )})`,
              color: `var(--${key === 'hazardous' ? 'hazard' : key})`,
            }))}
          />
          <p>
            <button type="button" className="btn" onClick={exportResults}>
              Pobierz wyniki jako CSV
            </button>
          </p>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Wiersz</th>
                  <th scope="col">Czas</th>
                  <th scope="col">Temp. °C</th>
                  <th scope="col">Wilg. %</th>
                  <th scope="col">Wiatr km/h</th>
                  <th scope="col">Ciśn. hPa</th>
                  <th scope="col">Klasa</th>
                  <th scope="col">Pewność</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.slice(0, PREVIEW_ROWS).map((r) => (
                  <tr key={r.row}>
                    <td>{r.row}</td>
                    <td>{r.time ? r.time.slice(0, 16) : '—'}</td>
                    <td>{formatNumber(r.temperature, 1)}</td>
                    <td>{formatNumber(r.humidity, 0)}</td>
                    <td>{formatNumber(r.wind_speed, 1)}</td>
                    <td>{formatNumber(r.pressure, 0)}</td>
                    <td>
                      <span className="csv-class" data-level={r.predicted_key}>
                        {r.predicted_class}
                      </span>
                    </td>
                    <td>{formatPercent(r[`p_${r.predicted_key}`])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {result.rows.length > PREVIEW_ROWS && (
            <p className="footnote">
              Podgląd pierwszych {PREVIEW_ROWS} wierszy — komplet w pobranym pliku.
            </p>
          )}
        </section>
      )}
    </>
  );

  return embedded ? content : <div className="page csv-page">{content}</div>;
}

export default Csv;
