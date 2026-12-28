import { useEffect, useState } from 'react';
import LoadingSpinner from './LoadingSpinner';
import api from '../api/axios';
import { apiError, formatPercent } from '../lib/air';
import '../styles/Statistics.css';

function MetricCells({ row }) {
  return (
    <>
      <td className="num">{row.accuracy != null ? formatPercent(row.accuracy, 2) : '—'}</td>
      <td className="num">
        {row.balanced_accuracy != null ? formatPercent(row.balanced_accuracy, 2) : '—'}
      </td>
      <td className="num">{row.f1 != null ? formatPercent(row.f1, 2) : '—'}</td>
    </>
  );
}

const SECTION_ORDER = ['hourly', 'hourly_24', 'daily', 'daily_per_h'];

function ModelBenchmarksView() {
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
          setError(apiError(err, 'Nie udało się wczytać metryk.'));
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="stats-body">
      {loading && <LoadingSpinner text="Wczytuję…" />}
      {error && !loading && (
        <div className="notice" role="alert">
          <p>{error}</p>
        </div>
      )}

      {data &&
        !loading &&
        SECTION_ORDER.map((id) => data.sections.find((s) => s.id === id))
          .filter(Boolean)
          .map((section) => (
            <section className="stats-section" key={section.id}>
              <h2>{section.title}</h2>
              {section.subtitle && <p className="stats-sub">{section.subtitle}</p>}
              <div className="table-scroll">
                <table className="data-table stats-table">
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      <th scope="col">Trafność</th>
                      <th scope="col">Balanced accuracy</th>
                      <th scope="col">F1 (macro)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {section.rows.map((row) => (
                      <tr
                        key={row.model}
                        className={row.production ? 'is-best' : undefined}
                      >
                        <td>
                          {row.model}
                          {row.production && <span className="tag">produkcja</span>}
                        </td>
                        <MetricCells row={row} />
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ))}
    </div>
  );
}

export default ModelBenchmarksView;