import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { toast } from 'react-toastify';
import AirScale from '../components/AirScale';
import CitySearch from '../components/CitySearch';
import ForecastStrip from '../components/ForecastStrip';
import LoadingSpinner from '../components/LoadingSpinner';
import PolandMap from '../components/PolandMap';
import { useAuth } from '../context/AuthContext';
import { useActiveLocation } from '../context/LocationContext';
import api from '../api/axios';
import {
  LEVELS,
  apiError,
  formatApiTime,
  formatCoord,
  formatDate,
  formatFixed,
  formatNumber,
  formatPercent,
} from '../lib/air';
import '../styles/Dashboard.css';

function Dashboard() {
  const { user, updateUser } = useAuth();
  const { location, isSaved, hasSaved, isOverridden, selectLocation, resetLocation } =
    useActiveLocation();

  const [air, setAir] = useState(null);
  const [airError, setAirError] = useState('');
  const [airLoading, setAirLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);
  const [batch, setBatch] = useState(undefined); // undefined = ładowanie, null = brak modeli
  const [prediction, setPrediction] = useState(null);
  const [saving, setSaving] = useState(false);

  // Dane na żywo dla aktywnej lokalizacji
  useEffect(() => {
    let cancelled = false;
    setAirLoading(true);
    setAirError('');
    api
      .get('/air/current', { params: { lat: location.latitude, lon: location.longitude } })
      .then((res) => {
        if (!cancelled) setAir(res.data);
      })
      .catch((err) => {
        if (cancelled) return;
        setAir(null);
        setAirError(apiError(err, 'Nie udało się pobrać danych o jakości powietrza.'));
      })
      .finally(() => {
        if (!cancelled) setAirLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [location.latitude, location.longitude, reloadKey]);

  // Ostatnio wytrenowane modele
  useEffect(() => {
    if (!user?.is_admin) return undefined; // modele trenuje i podgląda tylko administrator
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
  }, [user?.is_admin]);

  // Co model sądzi o bieżącej pogodzie
  useEffect(() => {
    setPrediction(null);
    if (!batch || !air) return undefined;
    const { temperature, humidity, wind_speed: windSpeed, pressure } = air;
    if ([temperature, humidity, windSpeed, pressure].some((v) => v == null)) return undefined;

    let cancelled = false;
    api
      .post('/ml/predict', { temperature, humidity, wind_speed: windSpeed, pressure })
      .then((res) => {
        if (!cancelled) setPrediction(res.data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [batch, air]);

  const saveAsDefault = async () => {
    setSaving(true);
    try {
      const response = await api.put('/user/profile', {
        city: location.name,
        city_latitude: location.latitude,
        city_longitude: location.longitude,
      });
      updateUser(response.data);
      toast.success(`${location.name} to teraz Twoja domyślna miejscowość.`);
    } catch (err) {
      console.error(err);
      toast.error('Nie udało się zapisać domyślnej miejscowości.');
    } finally {
      setSaving(false);
    }
  };

  const level = air?.level;
  const bestModel = batch?.models.find((m) => m.algorithm === batch.best_algorithm);
  const predictedProbability = prediction
    ? prediction.probabilities[prediction.predicted_class]
    : null;

  return (
    <div className="page">
      <div className="dash-top">
        <div className="dash-main">
          <section className="dash-head">
            <div className="place-row">
              <h1 className="place">{location.name}</h1>
              <CitySearch onSelectCity={selectLocation} placeholder="Zmień miejscowość" />
            </div>
            <p className="coords num">
              {formatCoord(location.latitude, location.longitude)}
              {isSaved && ', Twoja domyślna miejscowość'}
            </p>
            <div className="place-actions">
              {!user && (
                <p className="guest-cta">
                  Chcesz codzienną prognozę dla swojego miasta na e-mail?{' '}
                  <Link to="/register">Załóż konto</Link> albo <Link to="/login">zaloguj się</Link>.
                </p>
              )}
              {user && !isSaved && (
                <button type="button" className="link-btn" onClick={saveAsDefault} disabled={saving}>
                  Ustaw jako domyślną
                </button>
              )}
              {isOverridden && hasSaved && (
                <button type="button" className="link-btn" onClick={resetLocation}>
                  Wróć do domyślnej
                </button>
              )}
            </div>
          </section>

          {airLoading && !air && <LoadingSpinner text="Pobieram aktualne pomiary…" />}

          {airError && !airLoading && (
            <div className="notice" role="alert">
              <p>{airError}</p>
              <button type="button" className="btn btn-quiet btn-small" onClick={() => setReloadKey((k) => k + 1)}>
                Spróbuj ponownie
              </button>
            </div>
          )}

          {air && (
            <section className="reading" aria-live="polite">
              {level ? (
                <>
                  <p className="level" data-level={level.key}>
                    {level.label}
                  </p>
                  <p className="reading-line">
                    Stężenie PM2.5 wynosi{' '}
                    <strong className="num">{formatNumber(air.pm2_5)} µg/m³</strong>.{' '}
                    {LEVELS[level.key].advice}
                  </p>
                  <AirScale value={air.pm2_5} thresholds={air.thresholds} />
                </>
              ) : (
                <p className="reading-line">
                  Dla tego miejsca nie ma teraz żadnego odczytu PM2.5.
                </p>
              )}
              <p className="timestamp">
                {formatApiTime(air.time)} · {air.station ? 'GIOŚ' : air.source || 'Open-Meteo'}
              </p>
            </section>
          )}
        </div>

        <PolandMap location={location} onSelectCity={selectLocation} />
      </div>

      {air && (
        <>
          <section className="ledger-grid">
            <div>
              <h2>Pyły</h2>
              <dl className="ledger">
                <div className="ledger-row">
                  <dt>PM2.5</dt>
                  <dd>
                    {formatNumber(air.pm2_5)}
                    <small>µg/m³</small>
                  </dd>
                </div>
                <div className="ledger-row">
                  <dt>PM10</dt>
                  <dd>
                    {formatNumber(air.pm10)}
                    <small>µg/m³</small>
                  </dd>
                </div>
                {air.no2 != null && (
                  <div className="ledger-row">
                    <dt>NO₂</dt>
                    <dd>
                      {formatNumber(air.no2)}
                      <small>µg/m³</small>
                    </dd>
                  </div>
                )}
                <div className="ledger-row">
                  <dt>Europejski indeks AQI</dt>
                  <dd>{formatNumber(air.european_aqi, 0)}</dd>
                </div>
              </dl>
            </div>
            <div>
              <h2>Pogoda</h2>
              <dl className="ledger">
                <div className="ledger-row">
                  <dt>Temperatura</dt>
                  <dd>
                    {formatNumber(air.temperature)}
                    <small>°C</small>
                  </dd>
                </div>
                <div className="ledger-row">
                  <dt>Wilgotność</dt>
                  <dd>
                    {formatNumber(air.humidity, 0)}
                    <small>%</small>
                  </dd>
                </div>
                <div className="ledger-row">
                  <dt>Wiatr</dt>
                  <dd>
                    {formatNumber(air.wind_speed)}
                    <small>km/h</small>
                  </dd>
                </div>
                <div className="ledger-row">
                  <dt>Ciśnienie</dt>
                  <dd>
                    {formatNumber(air.pressure, 0)}
                    <small>hPa</small>
                  </dd>
                </div>
              </dl>
            </div>
          </section>

          <ForecastStrip latitude={location.latitude} longitude={location.longitude} />
        </>
      )}

      {user?.is_admin && batch !== undefined && (
        <section className="model-strip">
          <h2>Model prognozy</h2>
          {batch ? (
            <>
              <p>
                Najlepszy z wytrenowanych modeli to <strong>{bestModel?.label}</strong> (F1{' '}
                {formatFixed(bestModel?.metrics.f1)}). Uczył się na danych dla{' '}
                {batch.city || 'wskazanego punktu'} z okresu {formatDate(batch.dataset.period_start)}{' '}
                do {formatDate(batch.dataset.period_end)}.
              </p>
              {prediction && (
                <p>
                  Dla bieżącej pogody przewiduje poziom{' '}
                  <strong>{prediction.predicted_class}</strong> (pewność{' '}
                  {formatPercent(predictedProbability)}).
                </p>
              )}
              <div className="model-actions">
                <Link to="/analysis" className="btn">
                  Analizuj własne dane
                </Link>
                <Link to="/models" className="btn btn-quiet">
                  Porównaj modele
                </Link>
              </div>
            </>
          ) : (
            <>
              <p>
                Nie masz jeszcze wytrenowanych modeli. Wytrenuj je, żeby porównać algorytmy i
                klasyfikować własne dane pogodowe.
              </p>
              <div className="model-actions">
                <Link to="/models" className="btn">
                  Wytrenuj modele
                </Link>
              </div>
            </>
          )}
        </section>
      )}
    </div>
  );
}

export default Dashboard;
