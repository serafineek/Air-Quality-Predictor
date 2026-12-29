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
  formatNumber,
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
  const [saving, setSaving] = useState(false);

  // Dane na żywo dla aktywnej lokalizacji
  useEffect(() => {
    let cancelled = false;
    setAir(null);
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
              {isOverridden && hasSaved && !isSaved && (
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
                  <p className="footnote scale-note">
                    Skala wg dobowych progów WHO (≤15 µg/m³) i US EPA (&gt;35 µg/m³), zastosowanych tu
                    także do odczytów godzinowych — surowsza niż indeks GIOŚ.
                  </p>
                </>
              ) : (
                <p className="reading-line">
                  Dla tego miejsca nie ma teraz żadnego odczytu PM2.5.
                </p>
              )}
              <p className="timestamp">
                {formatApiTime(air.time)} ·{' '}
                {air.station
                  ? `GIOŚ: ${air.station}${
                      air.station_distance_km != null
                        ? ` (${formatNumber(air.station_distance_km, 1)} km)`
                        : ''
                    }`
                  : 'Model CAMS (brak aktualnego pomiaru GIOŚ w promieniu 40 km)'}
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
              <h2>Zanieczyszczenia</h2>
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
                  <dt>Europejski indeks AQI (CAMS)</dt>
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
    </div>
  );
}

export default Dashboard;
