import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import LoadingSpinner from './LoadingSpinner';
import api from '../api/axios';
import { apiError, formatPercent } from '../lib/air';
import '../styles/ProductionBenchmarks.css';

function BenchmarkTable({ section }) {
  return (
    <div className="prod-bench-block">
      <h3>{section.title}</h3>
      <p className="muted prod-bench-sub">{section.subtitle}</p>
      <div className="table-scroll">
        <table className="data-table prod-bench-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Trafność</th>
            </tr>
          </thead>
          <tbody>
            {section.rows.map((row) => (
              <tr key={row.model} className={row.production ? 'is-best' : undefined}>
                <td>
                  {row.model}
                  {row.production && <span className="tag">produkcja</span>}
                </td>
                <td className="num">{row.accuracy != null ? formatPercent(row.accuracy, 2) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Metryki produkcyjne (offline test 2024) — te same co na /statistics. */
function ProductionBenchmarks({ id = 'prod-benchmarks' }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    api
      .get('/data/benchmarks')
      .then((res) => !cancelled && setData(res.data))
      .catch((err) => {
        if (!cancelled) {
          setData(null);
          setError(apiError(err, 'Nie udało się wczytać metryk produkcyjnych.'));
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, []);

  const hourly = data?.sections?.find((s) => s.id === 'hourly');
  const daily = data?.sections?.find((s) => s.id === 'daily');

  return (
    <section className="panel prod-bench" id={id} aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Modele wdrożone w AirQ (porównanie offline)</h2>
      <p className="prod-bench-lede">
        To liczby z uczciwego testu 2024 — takie modele zasila prognozę na stronie głównej. Tabela
        XGBoost / LightGBM ~0,70 niżej dotyczy <strong>osobnego</strong> treningu na wgranym pliku CSV.
      </p>

      {loading && <LoadingSpinner text="Wczytuję metryki produkcyjne…" />}
      {error && !loading && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}

      {hourly && daily && !loading && (
        <div className="prod-bench-grid">
          <BenchmarkTable section={daily} />
          <BenchmarkTable section={hourly} />
        </div>
      )}

      {!loading && !error && (
        <p className="prod-bench-more">
          <Link to="/statistics">Pełne zestawienie (balanced accuracy, F1, horyzont 24 h) → Statystyki</Link>
        </p>
      )}
    </section>
  );
}

export default ProductionBenchmarks;