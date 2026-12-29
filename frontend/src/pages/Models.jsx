import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { toast } from 'react-toastify';
import BarList from '../components/BarList';
import ModelBenchmarksView from '../components/ModelBenchmarksView';
import CitySearch from '../components/CitySearch';
import LoadingSpinner from '../components/LoadingSpinner';
import { ColumnChart, ConfusionMatrix, Legend, LineChart, RocChart, ShapSummary } from '../components/Charts';
import Analysis from './Analysis';
import Csv from './Csv';
import { downloadCsv } from '../lib/csv';
import { useActiveLocation } from '../context/LocationContext';
import api from '../api/axios';
import {
  ALGORITHMS,
  DEFAULT_SELECTED,
  IMPORTANCE_LABELS,
  LEVEL_KEYS,
  LEVELS,
  METRICS,
  RECURRENT_MODELS,
  TABULAR_MODELS,
  apiError,
  formatCoord,
  formatDate,
  formatFixed,
  formatNumber,
  formatPercent,
} from '../lib/air';
import '../styles/Models.css';
import '../styles/Insights.css';

const PARAM_LABELS = {
  n_estimators: 'drzew',
  num_leaves: 'liści',
  subsample: 'próbkowanie',
  colsample_bytree: 'cechy drzewa',
  max_depth: 'głębokość',
  min_samples_leaf: 'min. liść',
  learning_rate: 'tempo',
  max_iter: 'iteracji',
  hidden_units: 'neuronów',
  hidden_layers: 'warstw',
  rf_trees: 'drzew w lesie',
  hgb_iter: 'iteracji boostingu',
  alpha: 'regularyzacja',
  l2_regularization: 'L2',
  hidden_size: 'neuronów',
  seq_len: 'okno (h)',
  epochs: 'epok',
};

function describeParams(params) {
  return Object.entries(params)
    .map(([key, value]) => `${PARAM_LABELS[key] || key} ${formatNumber(value, 3)}`)
    .join(', ');
}

const LEVEL_COLORS = {
  Dobry: 'var(--good)',
  Umiarkowany: 'var(--moderate)',
  Niebezpieczny: 'var(--hazard)',
};
const MODEL_COLORS = ['var(--series-1)', 'var(--series-2)', 'var(--red)', 'var(--moderate)', 'var(--series-3)', 'var(--good)'];

const MODEL_TABS = [
  { key: 'benchmarks', label: 'Skuteczność' },
  { key: 'analysis', label: 'Analiza' },
  { key: 'csv', label: 'Pliki CSV' },
  { key: 'train', label: 'Trening' },
];

function Models() {
  const [searchParams, setSearchParams] = useSearchParams();
  const rawTab = searchParams.get('tab');
  const activeTab = MODEL_TABS.some((t) => t.key === rawTab) ? rawTab : 'benchmarks';
  const setActiveTab = (next) => {
    setSearchParams(next === 'benchmarks' ? {} : { tab: next }, { replace: true });
  };

  const { location, selectLocation } = useActiveLocation();

  const [batch, setBatch] = useState(undefined); // undefined = ładowanie, null = brak modeli
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');
  const [source, setSource] = useState('csv');
  const [preset, setPreset] = useState('all');
  const [retrain, setRetrain] = useState(null);
  const [csvFile, setCsvFile] = useState(null);
  const [activeModel, setActiveModel] = useState(null);
  const timer = useRef(null);

  const training = job?.status === 'running';

  const loadBatch = async () => {
    try {
      const res = await api.get('/ml/models');
      setBatch(res.data);
      setActiveModel(res.data?.best_algorithm ?? null);
    } catch {
      setBatch(null);
    }
  };

  const loadRetrain = async () => {
    try {
      const res = await api.get('/ml/retraining');
      setRetrain(res.data);
    } catch {
      setRetrain(null);
    }
  };

  const runRetrain = async () => {
    try {
      const res = await api.post('/ml/retraining/run');
      setRetrain(res.data);
      toast.info('Douczanie ruszyło w tle. Wynik pojawi się za kilka minut.');
    } catch (err) {
      toast.error(apiError(err, 'Nie udało się uruchomić douczania.'));
    }
  };

  useEffect(() => {
    if (activeTab !== 'train') return undefined;
    loadBatch();
    loadRetrain();
    if (job?.status === 'running' && job?.job_id) {
      poll(job.job_id);
    }
    return () => clearInterval(timer.current);
  }, [activeTab]);

  // Odpytywanie o zakończenie ręcznego douczania, żeby przycisk nie wisiał na „Douczanie trwa…”.
  useEffect(() => {
    if (activeTab !== 'train' || !retrain?.running) return undefined;
    const id = setInterval(async () => {
      try {
        const res = await api.get('/ml/retraining');
        setRetrain(res.data);
        if (!res.data?.running) {
          clearInterval(id);
          await loadBatch();
          if (res.data?.message) toast.info(res.data.message);
        }
      } catch {
        clearInterval(id);
      }
    }, 3000);
    return () => clearInterval(id);
  }, [activeTab, retrain?.running]);

  const poll = (jobId) => {
    clearInterval(timer.current);
    timer.current = setInterval(async () => {
      try {
        const { data } = await api.get(`/ml/train/${jobId}`);
        setJob(data);
        if (data.status !== 'running') {
          clearInterval(timer.current);
          if (data.status === 'done') {
            await loadBatch();
            loadRetrain();
            toast.success('Modele wytrenowane i zapisane.');
          } else {
            setError(data.error || 'Trenowanie nie powiodło się.');
          }
        }
      } catch {
        clearInterval(timer.current);
        setJob(null);
        setError('Utracono połączenie z serwerem podczas treningu.');
      }
    }, 1500);
  };

  const selectedKeys =
    preset === 'recurrent'
      ? RECURRENT_MODELS
      : preset === 'tabular'
        ? TABULAR_MODELS
        : DEFAULT_SELECTED;
  const fixedModels = ALGORITHMS.filter((a) => selectedKeys.includes(a.key));

  const handleTrain = async (e) => {
    e.preventDefault();
    setError('');
    const modelSpecs = selectedKeys.map((algorithm) => ({ algorithm, params: {} }));
    try {
      let data;
      if (source === 'csv') {
        if (!csvFile) {
          setError('Wybierz plik CSV.');
          return;
        }
        const form = new FormData();
        form.append('file', csvFile);
        form.append('city', csvFile.name);
        form.append('models', JSON.stringify(modelSpecs));
        ({ data } = await api.post('/ml/train-csv', form, { timeout: 120000 }));
      } else {
        ({ data } = await api.post('/ml/train', {
          city: location.name,
          latitude: location.latitude,
          longitude: location.longitude,
          models: modelSpecs,
        }));
      }
      setJob(data);
      poll(data.job_id);
    } catch (err) {
      setError(apiError(err, 'Nie udało się uruchomić treningu.'));
    }
  };

  const active = batch?.models.find((m) => m.algorithm === activeModel) ?? batch?.models[0];
  const ds = batch?.dataset;
  const best = batch?.models.find((m) => m.algorithm === batch.best_algorithm);
  const totalRows = ds ? ds.n_samples : 0;
  const details = active?.details;

  return (
    <div className="page">
      <div className="page-head">
        <h1>Modele</h1>
      </div>

      <div className="tabs page-tabs" role="tablist" aria-label="Sekcje modeli">
        {MODEL_TABS.map((t) => (
          <button
            key={t.key}
            type="button"
            className="tab"
            role="tab"
            aria-selected={activeTab === t.key}
            aria-pressed={activeTab === t.key}
            onClick={() => setActiveTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {activeTab === 'benchmarks' && <ModelBenchmarksView />}
      {activeTab === 'analysis' && <Analysis embedded />}
      {activeTab === 'csv' && <Csv embedded />}

      {activeTab === 'train' && (
        <>
      <form className="panel train-form" onSubmit={handleTrain}>
        <div className="source-switch" role="group" aria-label="Źródło danych">
          <button type="button" className="tab" aria-pressed={source === 'openmeteo'} onClick={() => setSource('openmeteo')}>
            Dane z Open-Meteo
          </button>
          <button type="button" className="tab" aria-pressed={source === 'csv'} onClick={() => setSource('csv')}>
            Własny plik CSV
          </button>
        </div>

        {source === 'csv' && (
          <div className="csv-source">
            <div className="field">
              <label htmlFor="train-csv">Plik CSV z danymi godzinowymi</label>
              <input
                id="train-csv"
                type="file"
                accept=".csv,text/csv"
                onChange={(e) => setCsvFile(e.target.files?.[0] ?? null)}
              />
            </div>
            <p className="footnote">
              Wymagane: <code>time</code>, <code>temperature</code>, <code>humidity</code>,{' '}
              <code>wind_speed</code>, <code>pressure</code>, <code>pm2_5</code> (min. 500 wierszy).
              Dla wielu miast i douczania dodaj: <code>city</code>, <code>latitude</code>,{' '}
              <code>longitude</code>.
            </p>
          </div>
        )}

        <div className="train-place" hidden={source === 'csv'}>
          <div>
            <h2>Lokalizacja danych</h2>
            <p className="train-place-name">
              <strong>{location.name}</strong>{' '}
              <span className="muted num">{formatCoord(location.latitude, location.longitude)}</span>
            </p>
          </div>
          <div className="train-place-search">
            <CitySearch onSelectCity={selectLocation} placeholder="Zmień lokalizację" />
          </div>
        </div>

        <div className="fixed-set">
          <h2>Zestaw algorytmów</h2>
          <div className="source-switch" role="group" aria-label="Zestaw modeli do treningu">
            <button
              type="button"
              className="tab"
              aria-pressed={preset === 'all'}
              onClick={() => setPreset('all')}
            >
              Wszystkie (12)
            </button>
            <button
              type="button"
              className="tab"
              aria-pressed={preset === 'recurrent'}
              onClick={() => setPreset('recurrent')}
            >
              Sieci rekurencyjne (RNN / LSTM / GRU)
            </button>
            <button
              type="button"
              className="tab"
              aria-pressed={preset === 'tabular'}
              onClick={() => setPreset('tabular')}
            >
              Drzewiaste i MLP (6)
            </button>
          </div>
          <p className="muted">{fixedModels.map((a) => a.label).join(', ')}.</p>
          <p className="footnote">
            Trening aktualizuje modele używane w zakładkach Analiza i Pliki CSV (prognoza na stronie
            głównej korzysta z oddzielnych pakietów produkcyjnych). Sieci rekurencyjne (SimpleRNN,
            LSTM, GRU w wariantach jednokierunkowych i dwukierunkowych) uczą się na 12-godzinnych
            oknach sekwencji czasowych.
          </p>
        </div>

        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}

        <div className="train-actions">
          <button type="submit" className="btn" disabled={training}>
            {training ? 'Trenowanie…' : 'Trenuj modele'}
          </button>
          {!training && <span className="muted">Zwykle kilka minut.</span>}
        </div>

        {training && (
          <div className="progress" role="status" aria-live="polite">
            <div className="progress-track">
              <span className="progress-fill" style={{ width: `${Math.round((job.progress ?? 0) * 100)}%` }} />
            </div>
            <p className="muted">
              {job.message} ({Math.round((job.progress ?? 0) * 100)}%)
            </p>
          </div>
        )}
      </form>

      {retrain?.has_base && (
        <section className="panel retrain-panel" aria-labelledby="retrain-title">
          <h2 id="retrain-title">Automatyczne douczanie</h2>
          <dl className="retrain-grid">
            <div><dt>Zbiór uczący</dt><dd className="num">{retrain.base_rows.toLocaleString('pl-PL')} godz. do {formatDate(retrain.base_until)}</dd></div>
            <div><dt>Miasta</dt><dd>{retrain.cities.join(', ') || 'brak współrzędnych w pliku'}</dd></div>
            <div><dt>Nowe pomiary</dt><dd className="num">{retrain.new_hours} godz. (co {retrain.every_days} dni)</dd></div>
            <div><dt>Ostatnie douczanie</dt><dd>{retrain.last_retrain ? new Date(`${retrain.last_retrain}Z`).toLocaleString('pl-PL', { dateStyle: 'short', timeStyle: 'short' }) : 'brak'}</dd></div>
          </dl>
          {retrain.message && <p className="footnote">{retrain.message}</p>}
          {!retrain.cities.length && (
            <p className="footnote">
              Wymagane kolumny w CSV: <code>city</code>, <code>latitude</code>, <code>longitude</code>.
            </p>
          )}
          <button type="button" className="btn btn-quiet" onClick={runRetrain} disabled={retrain.running || training}>
            {retrain.running ? 'Douczanie trwa…' : 'Douczaj teraz'}
          </button>
        </section>
      )}

      {batch === undefined && <LoadingSpinner text="Wczytuję zapisane modele…" />}

      {batch && ds && (
        <section className="results">
          <h2 className="results-csv-title">Wyniki ostatniego treningu</h2>
          <p className="results-lede">
            <strong>{batch.city || 'Wybrany punkt'}</strong> · {formatDate(ds.period_start)} -{' '}
            {formatDate(ds.period_end)} ({formatNumber(ds.years ?? 0, 1)} lat, {ds.n_features ?? 4}{' '}
            cech). Trening: {formatNumber(ds.n_train, 0)} godz. (do {formatDate(ds.train_end)}),
            test: {formatNumber(ds.n_test, 0)} godz. (od {formatDate(ds.test_start)}).
          </p>

          {best && (
            <dl className="kpis">
              <div>
                <dt>Najlepszy model</dt>
                <dd>{best.label}</dd>
              </div>
              <div>
                <dt>F1 (macro)</dt>
                <dd className="num">{formatFixed(best.metrics.f1, 2)}</dd>
              </div>
              <div>
                <dt>AUC</dt>
                <dd className="num">{formatFixed(best.metrics.auc, 2)}</dd>
              </div>
              <div>
                <dt>Trafność (sama pogoda, test godzinowy)</dt>
                <dd className="num">{formatPercent(best.metrics.accuracy)}</dd>
                {ds.baseline_accuracy != null && (
                  <small>baseline: {formatPercent(ds.baseline_accuracy)}</small>
                )}
              </div>
            </dl>
          )}

          {best?.details?.short_term && (
            <p className="muted short-term">
              Z pomiarami z poprzednich dni: dziś {formatPercent(best.details.short_term.today.accuracy)}{' '}
              (F1 {formatFixed(best.details.short_term.today.f1, 2)}), jutro{' '}
              {formatPercent(best.details.short_term.tomorrow.accuracy)} (F1{' '}
              {formatFixed(best.details.short_term.tomorrow.f1, 2)}).
            </p>
          )}

          <div className="class-split" aria-label="Rozkład klas w danych">
            <div className="class-split-bar">
              {LEVEL_KEYS.map((key) => {
                const count = ds.class_distribution[LEVELS[key].label] ?? 0;
                return (
                  <span
                    key={key}
                    data-level={key}
                    className="class-split-part"
                    style={{ width: `${(count / totalRows) * 100}%` }}
                  />
                );
              })}
            </div>
            <ul className="class-split-legend">
              {LEVEL_KEYS.map((key) => {
                const count = ds.class_distribution[LEVELS[key].label] ?? 0;
                return (
                  <li key={key} data-level={key}>
                    <span className="swatch" style={{ background: 'var(--level)' }} />
                    {LEVELS[key].label}: {formatNumber(count, 0)} godz. ({formatPercent(count / totalRows)})
                  </li>
                );
              })}
            </ul>
          </div>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  {METRICS.map((metric) => (
                    <th scope="col" key={metric.key}>
                      {metric.label}
                    </th>
                  ))}
                  <th scope="col">F1 (CV)</th>
                  <th scope="col">Czas</th>
                </tr>
              </thead>
              <tbody>
                {batch.models.map((model) => (
                  <tr key={model.algorithm} className={model.algorithm === batch.best_algorithm ? 'is-best' : undefined}>
                    <td>
                      {model.label}
                      {model.algorithm === batch.best_algorithm && <span className="tag">najlepszy</span>}
                      <span className="param-line">{describeParams(model.params)}</span>
                    </td>
                    {METRICS.map((metric) => (
                      <td key={metric.key}>{formatFixed(model.metrics[metric.key])}</td>
                    ))}
                    <td>
                      {formatFixed(model.metrics.cv_f1_mean)}
                      {model.metrics.cv_f1_std != null && ` ± ${formatFixed(model.metrics.cv_f1_std)}`}
                    </td>
                    <td>{model.seconds != null ? `${formatNumber(model.seconds, 0)} s` : '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="footnote">
            Wybór modelu po średniej F1 (test + czasowa walidacja krzyżowa z tygodniową przerwą).
          </p>

          <p>
            <button
              type="button"
              className="btn btn-quiet btn-small"
              onClick={() =>
                downloadCsv(
                  'metryki-modeli.csv',
                  ['model', ...METRICS.map((m) => m.key), 'cv_f1_mean', 'cv_f1_std', 'sekundy'],
                  batch.models.map((m) => [
                    m.label,
                    ...METRICS.map((metric) => m.metrics[metric.key]),
                    m.metrics.cv_f1_mean,
                    m.metrics.cv_f1_std,
                    m.seconds,
                  ])
                )
              }
            >
              Pobierz metryki jako CSV
            </button>
          </p>

          <h3>Porównanie metryk</h3>
          <div className="metric-chart" role="img" aria-label="Porównanie metryk modeli">
            <ul className="legend">
              {batch.models.map((model, index) => (
                <li key={model.algorithm}>
                  <span className="swatch" style={{ background: MODEL_COLORS[index % MODEL_COLORS.length] }} />
                  {model.label}
                </li>
              ))}
            </ul>
            {METRICS.map((metric) => (
              <div className="metric-row" key={metric.key}>
                <span className="metric-name">{metric.label}</span>
                <div className="metric-lines">
                  {batch.models.map((model, index) => {
                    const value = model.metrics[metric.key];
                    return (
                      <div className="metric-line" key={model.algorithm}>
                        <span className="metric-track">
                          <span
                            className="metric-bar"
                            style={{
                              width: value == null ? 0 : `${value * 100}%`,
                              background: MODEL_COLORS[index % MODEL_COLORS.length],
                            }}
                          />
                        </span>
                        <span className="num">{formatFixed(value)}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {active && details && (
            <>
              <h3>Szczegóły modelu</h3>
              <div className="tabs" role="group" aria-label="Wybierz model">
                {batch.models.map((model) => (
                  <button
                    key={model.algorithm}
                    type="button"
                    className="tab"
                    aria-pressed={model.algorithm === active.algorithm}
                    onClick={() => setActiveModel(model.algorithm)}
                  >
                    {model.label}
                  </button>
                ))}
              </div>

              <div className="detail-grid">
                <div>
                  <h4>Macierz pomyłek</h4>
                  <ConfusionMatrix matrix={details.confusion} labels={details.per_class.map((c) => c.label)} />
                </div>
                <div>
                  <h4>Krzywe ROC</h4>
                  <RocChart
                    curves={details.roc}
                    colors={LEVEL_COLORS}
                    ariaLabel="Krzywe ROC dla klas jakości powietrza"
                  />
                </div>
              </div>

              <h4>Wyniki per klasa</h4>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Klasa</th>
                      <th scope="col">Precision</th>
                      <th scope="col">Recall</th>
                      <th scope="col">F1</th>
                      <th scope="col">AUC</th>
                      <th scope="col">Próbki</th>
                    </tr>
                  </thead>
                  <tbody>
                    {details.per_class.map((c) => (
                      <tr key={c.label}>
                        <td>{c.label}</td>
                        <td>{formatFixed(c.precision, 2)}</td>
                        <td>{formatFixed(c.recall, 2)}</td>
                        <td>{formatFixed(c.f1, 2)}</td>
                        <td>{formatFixed(c.auc, 2)}</td>
                        <td>{formatNumber(c.support, 0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="detail-grid">
                <div>
                  <h4>F1 w oknach walidacji</h4>
                  <ColumnChart
                    items={details.cv_folds.map((f) => ({
                      label: `okno ${f.fold}`,
                      value: f.f1,
                      color: 'var(--series-2)',
                    }))}
                    yMax={1}
                    valueFormat={(v) => formatNumber(v, 2)}
                    yLabel="F1 (CV)"
                    ariaLabel="F1 w kolejnych oknach walidacji"
                  />
                </div>
                <div>
                  <h4>Trafność w miesiącach testu</h4>
                  <LineChart
                    categories={details.monthly.map((m) => m.month.slice(2).replace('-', '/'))}
                    series={[
                      {
                        label: 'Trafność',
                        color: 'var(--red)',
                        values: details.monthly.map((m) => m.accuracy),
                      },
                    ]}
                    yMax={1}
                    yLabel="trafność (0–1)"
                    ariaLabel="Trafność modelu w kolejnych miesiącach"
                  />
                  <Legend items={[{ label: 'Trafność miesięczna', color: 'var(--red)' }]} />
                </div>
              </div>

              {details.shap && (
                <>
                  <h4>Wartości SHAP</h4>
                  <ShapSummary shap={details.shap} />
                </>
              )}

              <h4>Ważność cech (permutacyjna)</h4>
              <BarList
                items={Object.entries(active.feature_importance)
                  .map(([key, value]) => ({
                    key,
                    label: IMPORTANCE_LABELS[key] ?? key,
                    value,
                    display: formatPercent(value),
                  }))
                  .sort((a, b) => b.value - a.value)}
              />
            </>
          )}
        </section>
      )}
        </>
      )}
    </div>
  );
}

export default Models;
