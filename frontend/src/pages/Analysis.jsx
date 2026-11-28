import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { toast } from 'react-toastify';
import BarList from '../components/BarList';
import LoadingSpinner from '../components/LoadingSpinner';
import { ShapForce } from '../components/Charts';
import { useActiveLocation } from '../context/LocationContext';
import api from '../api/axios';
import {
  ALGORITHMS,
  FEATURES,
  OPTIONAL_FEATURES,
  LABEL_TO_KEY,
  LEVEL_KEYS,
  LEVELS,
  apiError,
  formatDate,
  formatNumber,
  formatPercent,
} from '../lib/air';
import '../styles/Analysis.css';

const EMPTY_VALUES = {
  temperature: '',
  humidity: '',
  wind_speed: '',
  pressure: '',
  wind_direction: '',
  precipitation: '',
  cloud_cover: '',
};

const round1 = (value) => (value == null ? '' : String(Math.round(value * 10) / 10));

function formatEffect(effect) {
  const points = Math.round(effect * 100);
  if (points === 0) return '0 p.p.';
  return `${points > 0 ? '+' : '−'}${Math.abs(points)} p.p.`;
}

function Analysis() {
  const { location } = useActiveLocation();

  const [batch, setBatch] = useState(undefined); // undefined = ładowanie, null = brak modeli
  const [values, setValues] = useState(EMPTY_VALUES);
  const [algorithm, setAlgorithm] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [filling, setFilling] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    api
      .get('/ml/models')
      .then((res) => {
        if (!cancelled) setBatch(res.data);
      })
      .catch(() => {
        if (!cancelled) setBatch(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const setValue = (key, value) => setValues((prev) => ({ ...prev, [key]: value }));

  const fillFromLive = async () => {
    setFilling(true);
    setError('');
    try {
      const { data } = await api.get('/air/current', {
        params: { lat: location.latitude, lon: location.longitude },
      });
      setValues({
        temperature: round1(data.temperature),
        humidity: round1(data.humidity),
        wind_speed: round1(data.wind_speed),
        pressure: round1(data.pressure),
        wind_direction: '',
        precipitation: '',
        cloud_cover: '',
      });
      toast.info(`Wstawiono bieżące dane dla ${location.name}.`);
    } catch (err) {
      setError(apiError(err, 'Nie udało się pobrać bieżących danych.'));
    } finally {
      setFilling(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const payload = Object.fromEntries(FEATURES.map((f) => [f.key, Number(values[f.key])]));
      OPTIONAL_FEATURES.forEach((f) => {
        if (values[f.key] !== '') payload[f.key] = Number(values[f.key]);
      });
      if (algorithm) payload.algorithm = algorithm;
      const { data } = await api.post('/ml/predict', payload);
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(apiError(err, 'Nie udało się sklasyfikować danych.'));
    } finally {
      setLoading(false);
    }
  };

  const trained = batch ? batch.models : [];
  const bestLabel = trained.find((m) => m.algorithm === batch?.best_algorithm)?.label;

  return (
    <div className="page">
      <div className="page-head">
        <h1>Analiza</h1>
        <p>
          Wpisz dane pogodowe dla jednej chwili, a wytrenowany model oceni, jaki poziom pyłu PM2.5
          jest wtedy najbardziej prawdopodobny.
        </p>
      </div>

      {batch === undefined && <LoadingSpinner text="Wczytuję modele…" />}

      {batch === null && (
        <div className="notice">
          <p>Żeby klasyfikować dane, najpierw wytrenuj modele.</p>
          <Link to="/models" className="btn btn-small">
            Przejdź do modeli
          </Link>
        </div>
      )}

      {batch && (
        <div className="analysis-layout">
          <form className="panel stack" onSubmit={handleSubmit}>
            <h2>Dane pogodowe</h2>

            <div className="analysis-fields">
              {FEATURES.map((feature) => (
                <div className="field" key={feature.key}>
                  <label htmlFor={feature.key}>{feature.label}</label>
                  <div className="input-unit">
                    <input
                      id={feature.key}
                      type="number"
                      inputMode="decimal"
                      step={feature.step}
                      min={feature.min}
                      max={feature.max}
                      required
                      value={values[feature.key]}
                      onChange={(e) => setValue(feature.key, e.target.value)}
                    />
                    <span>{feature.unit}</span>
                  </div>
                </div>
              ))}
            </div>

            <details className="analysis-extra">
              <summary>Dodatkowe dane (opcjonalnie)</summary>
              <p className="field-hint">
                Puste pola zastąpimy typową wartością z danych uczących.
              </p>
              <div className="analysis-fields">
                {OPTIONAL_FEATURES.map((feature) => (
                  <div className="field" key={feature.key}>
                    <label htmlFor={feature.key}>{feature.label}</label>
                    <div className="input-unit">
                      <input
                        id={feature.key}
                        type="number"
                        inputMode="decimal"
                        step={feature.step}
                        min={feature.min}
                        max={feature.max}
                        value={values[feature.key]}
                        onChange={(e) => setValue(feature.key, e.target.value)}
                      />
                      <span>{feature.unit}</span>
                    </div>
                  </div>
                ))}
              </div>
            </details>

            <button type="button" className="link-btn fill-btn" onClick={fillFromLive} disabled={filling}>
              {filling ? 'Pobieram…' : `Wstaw bieżące dane dla ${location.name}`}
            </button>

            <div className="field">
              <label htmlFor="algorithm">Model</label>
              <select
                id="algorithm"
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
              >
                <option value="">Najlepszy ({bestLabel})</option>
                {trained.map((model) => (
                  <option key={model.algorithm} value={model.algorithm}>
                    {model.label}
                  </option>
                ))}
              </select>
              <span className="field-hint">
                Wytrenowane dla {batch.city || 'wskazanego punktu'}, dane z{' '}
                {formatDate(batch.dataset.period_start)} do {formatDate(batch.dataset.period_end)}.
              </span>
            </div>

            {error && (
              <p className="form-error" role="alert">
                {error}
              </p>
            )}

            <button type="submit" className="btn" disabled={loading}>
              {loading ? 'Liczenie…' : 'Sklasyfikuj'}
            </button>
          </form>

          <section className="analysis-result" aria-live="polite">
            {result ? (
              <>
                <p className="level level-medium" data-level={result.predicted_key}>
                  {result.predicted_class}
                </p>
                <p className="result-meta">
                  Ocena modelu {result.algorithm_label}
                  {result.trained_for ? `, wytrenowanego dla ${result.trained_for}` : ''}.
                </p>

                <h3>Prawdopodobieństwo klas</h3>
                <BarList
                  items={LEVEL_KEYS.map((key) => ({
                    key,
                    label: LEVELS[key].label,
                    value: result.probabilities[LEVELS[key].label] ?? 0,
                    display: formatPercent(result.probabilities[LEVELS[key].label] ?? 0),
                    color: `var(--${key === 'hazardous' ? 'hazard' : key})`,
                  }))}
                />

                <h3>Co wpłynęło na wynik</h3>
                <ul className="contrib-list">
                  {result.contributions.map((item) => {
                    const sign = item.effect > 0 ? 'up' : item.effect < 0 ? 'down' : 'flat';
                    return (
                      <li key={item.feature} className="contrib-row">
                        <span className="contrib-name">
                          {item.label}{' '}
                          {item.value != null && (
                            <span className="num">
                              {formatNumber(item.value)} {item.unit}
                            </span>
                          )}
                        </span>
                        <span className="contrib-track">
                          <span
                            className="contrib-fill"
                            data-sign={sign}
                            style={{ width: `${Math.min(Math.abs(item.effect), 1) * 100}%` }}
                          />
                        </span>
                        <span className="num contrib-value">{formatEffect(item.effect)}</span>
                      </li>
                    );
                  })}
                </ul>
                <p className="footnote">
                  Wartość pokazuje, o ile punktów procentowych dana wartość zwiększa (+) lub
                  zmniejsza (−) prawdopodobieństwo klasy „{result.predicted_class}” w porównaniu
                  z typową, medianową wartością z danych uczących. To przybliżone wyjaśnienie
                  „co by było, gdyby”. Dokładniejsze wartości SHAP są niżej.
                </p>

                {result.shap && (
                  <>
                    <h3>Wartości SHAP</h3>
                    <ShapForce shap={result.shap} />
                  </>
                )}
              </>
            ) : (
              <p className="muted analysis-empty">
                Wpisz cztery wartości i wybierz „Sklasyfikuj”. Wynik pojawi się tutaj.
              </p>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

export default Analysis;
