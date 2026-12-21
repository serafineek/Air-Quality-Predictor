import { useEffect, useRef, useState } from 'react';
import { toast } from 'react-toastify';
import BarList from '../components/BarList';
import ModelBenchmarksView from '../components/ModelBenchmarksView';
import CitySearch from '../components/CitySearch';
import LoadingSpinner from '../components/LoadingSpinner';
import { ColumnChart, ConfusionMatrix, Legend, LineChart, RocChart, ShapSummary } from '../components/Charts';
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

function Models() {
  const { location, selectLocation } = useActiveLocation();

  const [batch, setBatch] = useState(undefined); // undefined = ładowanie, null = brak modeli
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');
  const [source, setSource] = useState('csv');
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
    loadBatch();
    loadRetrain();
    return () => clearInterval(timer.current);
  }, []);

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

  const fixedModels = ALGORITHMS.filter((a) => DEFAULT_SELECTED.includes(a.key));

  const handleTrain = async (e) => {
    e.preventDefault();
    setError('');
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
        ({ data } = await api.post('/ml/train-csv', form, { timeout: 120000 }));
      } else {
        ({ data } = await api.post('/ml/train', {
          city: location.name,
          latitude: location.latitude,
          longitude: location.longitude,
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

      <ModelBenchmarksView />

      <details className="panel csv-lab-details">
        <summary>Trening na pliku CSV (opcjonalnie)</summary>

      <form className="train-form" onSubmit={handleTrain}>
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
              Kolumny: <code>time</code> (godzinowa data i czas), <code>temperature</code>,{' '}
              <code>humidity</code>, <code>wind_speed</code>, <code>pressure</code>, <code>pm2_5</code>{' '}
              oraz opcjonalnie <code>wind_direction</code>, <code>precipitation</code>,{' '}
              <code>cloud_cover</code>. Jeden wiersz na godzinę, co najmniej 500 wierszy. Separator
              przecinek lub średnik. Kilka miast w jednym pliku: dodaj kolumny <code>city</code>,{' '}
              <code>latitude</code> i <code>longitude</code> (potrzebne też do automatycznego douczania).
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
          <h2>Modele</h2>
          <p className="muted">
            Za każdym razem uczy się ten sam, stały zestaw z parametrami dostrojonymi na
            pomiarach z GIOŚ: {fixedModels.map((a) => a.label).join(', ')}. Najlepszy z nich
            wybiera się sam i od razu zaczyna oceniać prognozę.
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
          {!training && (
            <span className="muted">Trening trwa od kilku do kilkunastu minut.</span>
          )}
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
          <h2 id="retrain-title">Douczanie</h2>
          <p className="muted">
            Aplikacja co kilka godzin zbiera świeże pomiary ze stacji GIOŚ dla miast z Twojego pliku
            i raz na {retrain.every_days} dni uczy modele od nowa na coraz większym zbiorze.
          </p>
          <dl className="retrain-grid">
            <div><dt>Zbiór uczący</dt><dd className="num">{retrain.base_rows.toLocaleString('pl-PL')} godz. do {retrain.base_until}</dd></div>
            <div><dt>Miasta</dt><dd>{retrain.cities.join(', ') || 'brak współrzędnych w pliku'}</dd></div>
            <div><dt>Nowe pomiary czekają</dt><dd className="num">{retrain.new_hours} godz.</dd></div>
            <div><dt>Ostatnie douczanie</dt><dd>{retrain.last_retrain ? new Date(`${retrain.last_retrain}Z`).toLocaleString('pl-PL', { dateStyle: 'short', timeStyle: 'short' }) : 'jeszcze nie było'}</dd></div>
          </dl>
          {retrain.message && <p className="footnote">{retrain.message}</p>}
          {!retrain.cities.length && (
            <p className="footnote">
              Douczanie wymaga w pliku kolumn city, latitude i longitude (jak w wszystkie-miasta.csv).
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
          <h2 className="results-csv-title">Wyniki ostatniego treningu CSV</h2>
          <p className="results-lede">
            Dane dla <strong>{batch.city || 'wskazanego punktu'}</strong>, {formatDate(ds.period_start)}
            {' – '}
            {formatDate(ds.period_end)} ({formatNumber(ds.years ?? 0, 1)} lat, {ds.n_features ?? 4}{' '}
            cech). Modele uczyły się na {formatNumber(ds.n_train, 0)} godzinach do{' '}
            {formatDate(ds.train_end)}, a sprawdzone zostały na {formatNumber(ds.n_test, 0)}{' '}
            godzinach od {formatDate(ds.test_start)}, czyli na czasie, którego nie widziały. Tak
            wygląda prawdziwa prognoza: uczymy się na przeszłości, przewidujemy przyszłość.
          </p>

          {best && (
            <dl className="kpis">
              <div>
                <dt>Najlepszy model</dt>
                <dd>{best.label}</dd>
              </div>
              <div>
                <dt>F1 (średnia po klasach)</dt>
                <dd className="num">{formatFixed(best.metrics.f1, 2)}</dd>
              </div>
              <div>
                <dt>AUC</dt>
                <dd className="num">{formatFixed(best.metrics.auc, 2)}</dd>
              </div>
              <div>
                <dt>Trafność, dni 3–10</dt>
                <dd className="num">{formatPercent(best.metrics.accuracy)}</dd>
                {ds.baseline_accuracy != null && (
                  <small>
                    zgadywanie najczęstszej klasy: {formatPercent(ds.baseline_accuracy)}
                  </small>
                )}
              </div>
            </dl>
          )}

          {best?.details?.short_term && (
            <p className="muted short-term">
              Gdy model zna pomiary z poprzednich dni, jak w prognozie na dziś i jutro, trafia
              lepiej: dziś {formatPercent(best.details.short_term.today.accuracy)} (F1{' '}
              {formatFixed(best.details.short_term.today.f1, 2)}), jutro{' '}
              {formatPercent(best.details.short_term.tomorrow.accuracy)} (F1{' '}
              {formatFixed(best.details.short_term.tomorrow.f1, 2)}). Na dalsze dni takich
              pomiarów jeszcze nie ma, więc tam liczy się sama pogoda.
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
                  <th scope="col">F1, walidacja krzyżowa</th>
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
                    <td>{model.seconds != null ? `${formatNumber(model.seconds, 0)} s` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="footnote">
            Najlepszy model wybieramy po średniej z F1 na teście i F1 z walidacji krzyżowej, więc
            liczy się też stabilność. Precision, Recall i F1 to średnie po trzech klasach, a AUC to
            średnia krzywych „jedna klasa kontra reszta”. Samo Accuracy łatwo zawyżyć, bo czystych
            godzin jest najwięcej, dlatego obok pokazujemy Balanced accuracy i F1. Walidacja
            krzyżowa jest czasowa (kolejne okna w przód), z tygodniową przerwą między nauką a
            sprawdzaniem.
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
                  <p className="footnote">
                    Wiersz to prawdziwa klasa, kolumna to odpowiedź modelu. Zielone pola na
                    przekątnej są trafieniami; procent liczony w obrębie wiersza (ile z danej
                    klasy model wykrył).
                  </p>
                </div>
                <div>
                  <h4>Krzywe ROC</h4>
                  <RocChart
                    curves={details.roc}
                    colors={LEVEL_COLORS}
                    ariaLabel="Krzywe ROC dla klas jakości powietrza"
                  />
                  <p className="footnote">
                    Im bliżej lewego górnego rogu, tym lepiej. Przekątna to losowe zgadywanie.
                  </p>
                </div>
              </div>

              <h4>Wyniki dla każdej klasy</h4>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Klasa</th>
                      <th scope="col">Precision</th>
                      <th scope="col">Recall</th>
                      <th scope="col">F1</th>
                      <th scope="col">AUC</th>
                      <th scope="col">Godzin w teście</th>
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
                  <h4>Stabilność: F1 w kolejnych oknach</h4>
                  <ColumnChart
                    items={details.cv_folds.map((f) => ({
                      label: `okno ${f.fold}`,
                      value: f.f1,
                      color: 'var(--series-2)',
                    }))}
                    yMax={1}
                    valueFormat={(v) => formatNumber(v, 2)}
                    yLabel="F1 (walidacja krzyżowa w czasie)"
                    ariaLabel="F1 w kolejnych oknach walidacji"
                  />
                </div>
                <div>
                  <h4>Trafność w kolejnych miesiącach testu</h4>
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
                    yLabel="trafność w miesiącu (0–1)"
                    ariaLabel="Trafność modelu w kolejnych miesiącach"
                  />
                  <Legend items={[{ label: 'Trafność miesięczna', color: 'var(--red)' }]} />
                </div>
              </div>

              {details.shap && (
                <>
                  <h4>Wartości SHAP: które cechy i jak wpływają na smog</h4>
                  <ShapSummary shap={details.shap} />
                  <p className="footnote">
                    SHAP (wartości Shapleya) pokazuje dla każdej godziny, o ile dana cecha
                    przesunęła prawdopodobieństwo smogu względem średniego przypadku. W
                    przeciwieństwie do ważności permutacyjnej widać tu też kierunek: np. niska
                    temperatura (niebieskie punkty) zwiększa szansę na smog, więc leży po prawej
                    stronie.
                  </p>
                </>
              )}

              <h4>Co najmocniej wpływa na wynik</h4>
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
              <p className="footnote">
                Ważność liczona metodą permutacji na danych testowych: mieszamy wartości danej
                grupy cech (np. temperatura razem z jej średnią z doby) i patrzymy, o ile spada
                F1. Im większy spadek, tym ważniejsza grupa. To pokazuje, na czym model opiera
                decyzje, a nie w którą stronę dana cecha działa.
              </p>
            </>
          )}
        </section>
      )}
      </details>
    </div>
  );
}

export default Models;
